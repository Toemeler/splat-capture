import ARKit
import AVFoundation
import CoreImage
import UIKit
import simd

/// Captures full-resolution stills automatically while you walk around the object.
/// A new photo is taken whenever the phone has moved or turned enough since the last
/// one, but only while it is steady enough to give a sharp image. Every photo is saved
/// with its ARKit camera pose and intrinsics in a Nerfstudio-style transforms.json,
/// so splat trainers (Nerfstudio/gsplat, Postshot, Brush, ...) can skip COLMAP or use it as a prior.
final class CaptureEngine: NSObject, ObservableObject, ARSessionDelegate {
    // MARK: Tuning
    /// Take a photo after this much movement (metres) ...
    private let minTranslation: Float = 0.06
    /// ... or this much rotation (degrees).
    private let minRotationDeg: Float = 7
    /// Skip frames while the phone turns faster than this (rad/s) – avoids motion blur.
    private let maxAngularSpeed: Float = 0.9
    /// Skip frames while the phone moves faster than this (m/s).
    private let maxLinearSpeed: Float = 0.8
    /// Longest allowed shutter time once exposure is locked.
    private let maxShutter = CMTime(value: 1, timescale: 250)
    private let jpegQuality: CGFloat = 0.97

    // MARK: Published UI state
    @Published var photoCount = 0
    @Published var isCapturing = false
    @Published var status = "Point at the object, then press record"
    @Published var warning = false
    @Published var cameraInfo = ""
    @Published var flash = false

    let session = ARSession()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let writeQueue = DispatchQueue(label: "splat.write", qos: .userInitiated)

    private var captureInFlight = false
    private var lastCapturePose: simd_float4x4?
    private var prevPose: simd_float4x4?
    private var prevTime: TimeInterval = 0
    private var supportsHighRes = false

    private var sessionDir: URL?
    private var frames: [[String: Any]] = []
    private var intrinsicsHeader: [String: Any] = [:]

    override init() {
        super.init()
        session.delegate = self
    }

    // MARK: Session setup
    func startPreview() {
        guard ARWorldTrackingConfiguration.isSupported else {
            status = "ARKit world tracking not supported"; warning = true; return
        }
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.isAutoFocusEnabled = true
        config.environmentTexturing = .none
        config.planeDetection = []

        if #available(iOS 16.0, *),
           let hiRes = ARWorldTrackingConfiguration.recommendedVideoFormatForHighResolutionFrameCapturing {
            config.videoFormat = hiRes
            supportsHighRes = true
        } else if let best = ARWorldTrackingConfiguration.supportedVideoFormats
                    .max(by: { $0.imageResolution.width * $0.imageResolution.height < $1.imageResolution.width * $1.imageResolution.height }) {
            config.videoFormat = best
        }
        if #available(iOS 16.0, *) {
            config.videoHDRAllowed = false // HDR fusion changes look between shots – bad for splats
        }
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        cameraInfo = supportsHighRes ? "Full-resolution stills" : "Video-resolution frames"
    }

    // MARK: Start / stop
    func start() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let fmt = DateFormatter(); fmt.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        let dir = docs.appendingPathComponent("capture_\(fmt.string(from: Date()))", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir.appendingPathComponent("images"),
                                                 withIntermediateDirectories: true)
        sessionDir = dir
        frames = []
        intrinsicsHeader = [:]
        lastCapturePose = nil
        photoCount = 0
        lockCameraSettings()
        isCapturing = true
        status = "Walk slowly around the object"
        UIApplication.shared.isIdleTimerDisabled = true
    }

    func stop() {
        isCapturing = false
        unlockCameraSettings()
        UIApplication.shared.isIdleTimerDisabled = false
        writeTransforms()
        status = "Saved \(photoCount) photos – open the Files app › SplatCapture"
        warning = false
    }

    // MARK: Camera locking (consistent exposure/colour across all photos = cleaner splats)
    private func lockCameraSettings() {
        guard #available(iOS 16.0, *),
              let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else { return }
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }

            // Keep current brightness but cap the shutter to freeze motion, compensating with ISO.
            let cur = device.exposureDuration
            let curISO = device.iso
            var shutter = cur
            if CMTimeCompare(cur, maxShutter) > 0 { shutter = maxShutter }
            let gain = Float(CMTimeGetSeconds(cur) / CMTimeGetSeconds(shutter))
            let iso = min(max(curISO * gain, device.activeFormat.minISO), device.activeFormat.maxISO)
            if device.isExposureModeSupported(.custom) {
                device.setExposureModeCustom(duration: shutter, iso: iso, completionHandler: nil)
            }
            if device.isWhiteBalanceModeSupported(.locked) {
                device.whiteBalanceMode = .locked
            }
            let ms = Int((CMTimeGetSeconds(shutter) * 1000).rounded())
            DispatchQueue.main.async {
                self.cameraInfo = "Locked: 1/\(Int((1 / CMTimeGetSeconds(shutter)).rounded()))s (\(ms) ms) · ISO \(Int(iso)) · WB locked"
            }
        } catch {
            print("Camera lock failed: \(error)")
        }
    }

    private func unlockCameraSettings() {
        guard #available(iOS 16.0, *),
              let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else { return }
        do {
            try device.lockForConfiguration()
            if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
            if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) { device.whiteBalanceMode = .continuousAutoWhiteBalance }
            device.unlockForConfiguration()
        } catch {}
    }

    // MARK: Per-frame decision
    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let pose = frame.camera.transform
        let t = frame.timestamp
        defer { prevPose = pose; prevTime = t }

        guard isCapturing else { return }

        if case .limited(let reason) = frame.camera.trackingState {
            setStatus(reason == .excessiveMotion ? "Too fast – slow down" : "Tracking limited – move steadily", warn: true)
            return
        }
        if case .notAvailable = frame.camera.trackingState { return }

        // Current motion speed (for sharpness)
        if let p = prevPose, t > prevTime {
            let dt = Float(t - prevTime)
            let lin = simd_distance(position(p), position(pose)) / dt
            let ang = angle(between: p, and: pose) / dt
            if ang > maxAngularSpeed || lin > maxLinearSpeed {
                setStatus("Slow down a little", warn: true)
                return
            }
        }

        guard !captureInFlight else { return }

        if let last = lastCapturePose {
            let moved = simd_distance(position(last), position(pose))
            let turned = angle(between: last, and: pose) * 180 / .pi
            guard moved >= minTranslation || turned >= minRotationDeg else {
                setStatus("Keep going around", warn: false)
                return
            }
        }
        capture(fallback: frame)
    }

    private func capture(fallback frame: ARFrame) {
        captureInFlight = true
        if #available(iOS 16.0, *), supportsHighRes {
            session.captureHighResolutionFrame { [weak self] hiFrame, error in
                DispatchQueue.main.async {
                    guard let self else { return }
                    if let hiFrame { self.save(frame: hiFrame) }
                    else { print("Hi-res capture failed: \(String(describing: error))"); self.save(frame: frame) }
                }
            }
        } else {
            save(frame: frame)
        }
    }

    // MARK: Saving
    private func save(frame: ARFrame) {
        guard let dir = sessionDir, isCapturing else { captureInFlight = false; return }
        let pose = frame.camera.transform
        let K = frame.camera.intrinsics
        let res = frame.camera.imageResolution
        let index = photoCount + 1
        let name = String(format: "frame_%05d.jpg", index)
        lastCapturePose = pose
        photoCount = index
        setStatus("Keep going around", warn: false)
        flash = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.06) { self.flash = false }

        if intrinsicsHeader.isEmpty {
            intrinsicsHeader = [
                "camera_model": "OPENCV",
                "fl_x": K[0][0], "fl_y": K[1][1],
                "cx": K[2][0], "cy": K[2][1],
                "w": Int(res.width), "h": Int(res.height),
                "k1": 0, "k2": 0, "p1": 0, "p2": 0
            ]
        }
        frames.append([
            "file_path": "images/\(name)",
            "transform_matrix": matrixRows(pose), // ARKit camera axes == OpenGL/Nerfstudio convention
            "fl_x": K[0][0], "fl_y": K[1][1], "cx": K[2][0], "cy": K[2][1],
            "w": Int(res.width), "h": Int(res.height)
        ])

        let buffer = frame.capturedImage
        let url = dir.appendingPathComponent("images").appendingPathComponent(name)
        // Release capture lock as soon as the pixel buffer is retained; encode in background.
        captureInFlight = false
        writeQueue.async { [ciContext, jpegQuality] in
            let image = CIImage(cvPixelBuffer: buffer)
            let cs = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpaceCreateDeviceRGB()
            let opts = [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): jpegQuality]
            if let data = ciContext.jpegRepresentation(of: image, colorSpace: cs, options: opts) {
                try? data.write(to: url)
            }
        }
        if index % 10 == 0 { writeTransforms() }
    }

    private func writeTransforms() {
        guard let dir = sessionDir else { return }
        var json = intrinsicsHeader
        json["frames"] = frames
        json["source"] = "SplatCapture (ARKit poses, landscape sensor orientation)"
        let snapshot = json
        writeQueue.async {
            if let data = try? JSONSerialization.data(withJSONObject: snapshot, options: [.prettyPrinted, .sortedKeys]) {
                try? data.write(to: dir.appendingPathComponent("transforms.json"))
            }
        }
    }

    // MARK: Helpers
    private func setStatus(_ s: String, warn: Bool) {
        if status != s { status = s }
        if warning != warn { warning = warn }
    }
    private func position(_ m: simd_float4x4) -> SIMD3<Float> { SIMD3(m.columns.3.x, m.columns.3.y, m.columns.3.z) }
    private func angle(between a: simd_float4x4, and b: simd_float4x4) -> Float {
        let qa = simd_quatf(a), qb = simd_quatf(b)
        let d = abs(simd_dot(qa.vector, qb.vector))
        return 2 * acos(min(1, d))
    }
    private func matrixRows(_ m: simd_float4x4) -> [[Float]] {
        (0..<4).map { r in [m.columns.0[r], m.columns.1[r], m.columns.2[r], m.columns.3[r]] }
    }
}
