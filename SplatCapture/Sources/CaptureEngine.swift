import ARKit
import AVFoundation
import CoreImage
import ImageIO
import UIKit
import UniformTypeIdentifiers
import simd

/// Captures full-resolution stills automatically while you walk around the object and stores
/// everything a Gaussian-splat trainer can use:
///  images/frame_NNNNN.jpg        full-res stills (landscape sensor orientation)
///  depth/frame_NNNNN.png         LiDAR depth, 16-bit millimetres (LiDAR devices)
///  confidence/frame_NNNNN.png    LiDAR confidence 0/1/2 (8-bit)
///  transforms.json               Nerfstudio format: per-frame pose + intrinsics + exposure/ISO/lens/
///                                sharpness/tracking, depth paths, ply_file_path
///  sparse_pc.ply                 coloured initial point cloud (LiDAR back-projection + ARKit features)
///  capture.json                  name, device, settings
final class CaptureEngine: NSObject, ObservableObject, ARSessionDelegate {
    // MARK: Tuning
    private let minTranslation: Float = 0.06      // metres between photos
    private let minRotationDeg: Float = 7         // or degrees of rotation
    private let maxAngularSpeed: Float = 0.35     // rad/s – blur guard
    private let maxLinearSpeed: Float = 0.25      // m/s – blur guard
    private let maxShutter = CMTime(value: 1, timescale: 250)
    private let jpegQuality: CGFloat = 0.97
    private let depthStride = 4                   // LiDAR pixels → point cloud sampling
    private let minDepth: Float = 0.1, maxDepth: Float = 5.0

    // MARK: UI state
    @Published var photoCount = 0
    @Published var isCapturing = false
    @Published var status = "Tap the object to focus, then press record"
    @Published var warning = false
    @Published var cameraInfo = ""
    @Published var flash = false
    @Published var focusLocked = false
    @Published var depthAvailable = false
    @Published var pointCount = 0

    let session = ARSession()
    let dir: URL
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let writeQueue = DispatchQueue(label: "splat.write", qos: .userInitiated)

    private var config = ARWorldTrackingConfiguration()
    private var supportsHighRes = false
    private var captureInFlight = false
    private var lastCapturePose: simd_float4x4?
    private var prevPose: simd_float4x4?
    private var prevTime: TimeInterval = 0
    private var lastSpeed: (lin: Float, ang: Float) = (0, 0)
    private var frames: [[String: Any]] = []
    private var header: [String: Any] = [:]
    private var lockedShutter: Double = 0, lockedISO: Float = 0
    private var pointsBytes = 0   // only touched on writeQueue
    private var pendingWrites = 0 // photos still being encoded (memory back-pressure)
    private let maxPendingWrites = 2
    /// Sharpness of recent accepted frames (preview resolution) – a new photo must reach 75 % of their median.
    private var recentSharpness: [Double] = []

    // Smart focus: a 3D point in the world the camera keeps focused on while you walk around it.
    private var focusTarget: SIMD3<Float>?
    private var focusDistanceAtLastAF: Float = 0
    private var lastFocusUpdate: TimeInterval = 0
    private var lastAutoPick: TimeInterval = 0
    private var viewSize: CGSize = .zero
    private var userPickedTarget = false
    /// On-screen position of the focus target (for the reticle), nil when off screen.
    @Published var focusScreenPoint: CGPoint?
    @Published var focusing = false

    init(directory: URL) {
        dir = directory
        super.init()
        session.delegate = self
        for sub in ["images", "depth", "confidence"] {
            try? FileManager.default.createDirectory(at: dir.appendingPathComponent(sub), withIntermediateDirectories: true)
        }
        // Continue an existing capture.
        if let data = try? Data(contentsOf: dir.appendingPathComponent("transforms.json")),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            frames = json["frames"] as? [[String: Any]] ?? []
            header = json.filter { $0.key != "frames" }
        }
        photoCount = frames.count
        let attrs = try? FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent("points.bin").path)
        pointsBytes = (attrs?[.size] as? Int) ?? 0
        pointCount = pointsBytes / 15
    }

    // MARK: Session
    func startSession() {
        guard ARWorldTrackingConfiguration.isSupported else {
            status = "ARKit world tracking not supported"; warning = true; return
        }
        config.worldAlignment = .gravity
        config.isAutoFocusEnabled = false // we drive focus ourselves (smart 3D focus)
        config.environmentTexturing = .none
        config.planeDetection = []
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            config.frameSemantics.insert(.sceneDepth)
            depthAvailable = true
        }
        if #available(iOS 16.0, *),
           let hiRes = ARWorldTrackingConfiguration.recommendedVideoFormatForHighResolutionFrameCapturing {
            config.videoFormat = hiRes
            supportsHighRes = true
        } else if let best = ARWorldTrackingConfiguration.supportedVideoFormats
                    .max(by: { $0.imageResolution.width * $0.imageResolution.height < $1.imageResolution.width * $1.imageResolution.height }) {
            config.videoFormat = best
        }
        if #available(iOS 16.0, *) { config.videoHDRAllowed = false }
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        cameraInfo = supportsHighRes ? "Full-resolution stills" : "Video-resolution frames"
        if !frames.isEmpty { status = "Continuing – \(frames.count) photos so far (new poses start fresh)" }
    }

    // MARK: Smart focus
    // Tap = pick the object. We find its 3D position (LiDAR depth -> raycast -> feature points),
    // then every frame project it back into the image, keep the focus point on it, and refocus
    // only when your distance to it changes. Photos are never taken while the lens is moving.
    // Without a tap, the object in the centre of the screen is picked automatically.

    func setViewSize(_ size: CGSize) { viewSize = size }

    func focus(at point: CGPoint, in size: CGSize) {
        viewSize = size
        guard let frame = session.currentFrame, size.width > 0, size.height > 0 else { return }
        let viewNorm = CGPoint(x: point.x / size.width, y: point.y / size.height)
        let p = viewNorm.applying(frame.displayTransform(for: .portrait, viewportSize: size).inverted())
        let img = CGPoint(x: min(max(p.x, 0), 1), y: min(max(p.y, 0), 1))
        userPickedTarget = true
        focusTarget = locate3D(frame, img)
        focusDistanceAtLastAF = 0
        updateFocus(frame, force: true)
    }

    /// 3D world point behind a normalized image point.
    private func locate3D(_ frame: ARFrame, _ img: CGPoint) -> SIMD3<Float> {
        let K = frame.camera.intrinsics, T = frame.camera.transform
        let res = frame.camera.imageResolution
        let px = Float(img.x) * Float(res.width), py = Float(img.y) * Float(res.height)
        func unproject(_ d: Float) -> SIMD3<Float> {
            let c = SIMD4<Float>((px - K[2][0]) / K[0][0] * d, -(py - K[2][1]) / K[1][1] * d, -d, 1)
            let w = T * c
            return SIMD3(w.x, w.y, w.z)
        }
        // 1) LiDAR: median depth in a small window around the point.
        if let dm = frame.sceneDepth?.depthMap {
            CVPixelBufferLockBaseAddress(dm, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(dm, .readOnly) }
            let w = CVPixelBufferGetWidth(dm), h = CVPixelBufferGetHeight(dm), row = CVPixelBufferGetBytesPerRow(dm)
            if let base = CVPixelBufferGetBaseAddress(dm), w > 0, h > 0 {
                let cx = min(max(Int(img.x * CGFloat(w)), 0), w - 1), cy = min(max(Int(img.y * CGFloat(h)), 0), h - 1)
                var vals: [Float] = []
                for y in max(0, cy - 3)...min(h - 1, cy + 3) {
                    let r = base.advanced(by: y * row).assumingMemoryBound(to: Float32.self)
                    for x in max(0, cx - 3)...min(w - 1, cx + 3) where r[x].isFinite && r[x] > 0.05 {
                        vals.append(r[x])
                    }
                }
                if !vals.isEmpty { return unproject(vals.sorted()[vals.count / 2]) }
            }
        }
        // 2) Raycast against estimated geometry.
        let q = frame.raycastQuery(from: img, allowing: .estimatedPlane, alignment: .any)
        if let hit = session.raycast(q).first {
            let c = hit.worldTransform.columns.3
            return SIMD3(c.x, c.y, c.z)
        }
        // 3) Nearest ARKit feature point.
        if let raw = frame.rawFeaturePoints {
            var bestD: Float = 0.06
            var best: SIMD3<Float>?
            for wp in raw.points {
                guard let ip = project(wp, frame) else { continue }
                let dd = hypot(Float(ip.x - img.x), Float(ip.y - img.y))
                if dd < bestD { bestD = dd; best = wp }
            }
            if let best { return best }
        }
        // 4) Fallback: 60 cm in front.
        return unproject(0.6)
    }

    /// World point -> normalized image point (nil when behind the camera).
    private func project(_ wp: SIMD3<Float>, _ frame: ARFrame) -> CGPoint? {
        let c = frame.camera.transform.inverse * SIMD4<Float>(wp, 1)
        guard c.z < -0.02 else { return nil }
        let K = frame.camera.intrinsics, res = frame.camera.imageResolution
        let u = (K[0][0] * (c.x / -c.z) + K[2][0]) / Float(res.width)
        let v = (K[1][1] * (-c.y / -c.z) + K[2][1]) / Float(res.height)
        guard u.isFinite, v.isFinite else { return nil }
        return CGPoint(x: CGFloat(u), y: CGFloat(v))
    }

    private func updateFocus(_ frame: ARFrame, force: Bool = false) {
        guard #available(iOS 16.0, *),
              let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else { return }
        let adjusting = device.isAdjustingFocus
        if focusing != adjusting { focusing = adjusting }
        let locked = !adjusting && focusTarget != nil
        if focusLocked != locked { focusLocked = locked }

        guard force || frame.timestamp - lastFocusUpdate > 0.1 else { return }

        // Auto-pick the centre object until the user taps (only while not recording).
        if !userPickedTarget, !isCapturing, case .normal = frame.camera.trackingState,
           focusTarget == nil || frame.timestamp - lastAutoPick > 0.8 {
            lastAutoPick = frame.timestamp
            focusTarget = locate3D(frame, CGPoint(x: 0.5, y: 0.5))
        }
        lastFocusUpdate = frame.timestamp
        guard let target = focusTarget else { return }

        guard let img = project(target, frame), img.x > 0.02, img.x < 0.98, img.y > 0.02, img.y < 0.98 else {
            if focusScreenPoint != nil { focusScreenPoint = nil }
            return
        }
        if viewSize.width > 0 {
            let v = img.applying(frame.displayTransform(for: .portrait, viewportSize: viewSize))
            focusScreenPoint = CGPoint(x: v.x * viewSize.width, y: v.y * viewSize.height)
        }
        let t = frame.camera.transform.columns.3
        let dist = simd_distance(SIMD3(t.x, t.y, t.z), target)
        let needAF = focusDistanceAtLastAF <= 0 || abs(dist - focusDistanceAtLastAF) / focusDistanceAtLastAF > 0.07
        guard (try? device.lockForConfiguration()) != nil else { return }
        defer { device.unlockForConfiguration() }
        if device.isFocusPointOfInterestSupported { device.focusPointOfInterest = img }
        if needAF, !adjusting, device.isFocusModeSupported(.autoFocus) {
            device.focusMode = .autoFocus   // one focus pass on the target, then the lens holds
            focusDistanceAtLastAF = dist
            focusing = true
        }
    }

    // MARK: Record / pause / finish
    func record() {
        lastCapturePose = nil
        lockExposure()
        isCapturing = true
        status = "Walk slowly around the object"
        UIApplication.shared.isIdleTimerDisabled = true
    }

    func pause() {
        guard isCapturing else { return }
        isCapturing = false
        unlockExposure()
        UIApplication.shared.isIdleTimerDisabled = false
        writeOutputs()
        status = "Paused – \(photoCount) photos saved"
        warning = false
    }

    func finish() {
        if isCapturing { pause() } else { writeOutputs() }
    }

    // MARK: Exposure/WB lock – consistent colour + short shutter
    private func lockExposure() {
        guard #available(iOS 16.0, *),
              let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else { return }
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            let cur = device.exposureDuration
            var shutter = cur
            if CMTimeCompare(cur, maxShutter) > 0 { shutter = maxShutter }
            let gain = Float(CMTimeGetSeconds(cur) / CMTimeGetSeconds(shutter))
            let iso = min(max(device.iso * gain, device.activeFormat.minISO), device.activeFormat.maxISO)
            if device.isExposureModeSupported(.custom) {
                device.setExposureModeCustom(duration: shutter, iso: iso, completionHandler: nil)
            }
            if device.isWhiteBalanceModeSupported(.locked) { device.whiteBalanceMode = .locked }
            lockedShutter = CMTimeGetSeconds(shutter); lockedISO = iso
            cameraInfo = "1/\(Int((1 / lockedShutter).rounded()))s · ISO \(Int(iso)) · WB locked" + (focusLocked ? " · AF-L" : "")
        } catch { print("lock failed: \(error)") }
    }

    private func unlockExposure() {
        guard #available(iOS 16.0, *),
              let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else { return }
        try? device.lockForConfiguration()
        if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
        if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) { device.whiteBalanceMode = .continuousAutoWhiteBalance }
        device.unlockForConfiguration()
    }

    // MARK: Per-frame trigger
    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let pose = frame.camera.transform
        let t = frame.timestamp
        defer { prevPose = pose; prevTime = t }
        updateFocus(frame)
        guard isCapturing else { return }

        switch frame.camera.trackingState {
        case .notAvailable: return
        case .limited(let reason):
            setStatus(reason == .excessiveMotion ? "Too fast – slow down" : "Tracking limited – move steadily", warn: true)
            return
        case .normal: break
        }

        if let p = prevPose, t - prevTime > 0.001 {
            let dt = Float(t - prevTime)
            lastSpeed = (simd_distance(position(p), position(pose)) / dt, angle(p, pose) / dt)
            if lastSpeed.ang > maxAngularSpeed || lastSpeed.lin > maxLinearSpeed {
                setStatus("Slow down a little", warn: true)
                return
            }
        }
        guard !captureInFlight else { return }
        if focusing { setStatus("Focusing…", warn: false); return }
        if pendingWrites >= maxPendingWrites { setStatus("Saving…", warn: false); return }
        if let last = lastCapturePose {
            let moved = simd_distance(position(last), position(pose))
            let turned = angle(last, pose) * 180 / .pi
            guard moved >= minTranslation || turned >= minRotationDeg else {
                setStatus("Keep going around", warn: false); return
            }
        }
        capture(trigger: frame)
    }

    private func capture(trigger: ARFrame) {
        // Live blur check on the preview frame before spending a full-res capture on it.
        let sharp = Self.sharpness(trigger.capturedImage)
        if recentSharpness.count >= 5 {
            let med = recentSharpness.sorted()[recentSharpness.count / 2]
            if sharp < med * 0.75 {
                setStatus("Hold steady…", warn: true)
                return
            }
        }
        recentSharpness.append(sharp)
        if recentSharpness.count > 25 { recentSharpness.removeFirst() }
        captureInFlight = true
        lastCapturePose = trigger.camera.transform
        // Grab what we need from the 60 Hz frame now (depth, features); don't retain the ARFrame.
        let aux = AuxData(frame: trigger)
        let fallback = StillData(frame: trigger)
        if #available(iOS 16.0, *), supportsHighRes {
            session.captureHighResolutionFrame { [weak self] hi, error in
                DispatchQueue.main.async {
                    guard let self else { return }
                    if let hi { self.save(still: StillData(frame: hi), aux: aux) }
                    else { print("hi-res failed: \(String(describing: error))"); self.save(still: fallback, aux: aux) }
                }
            }
        } else {
            save(still: StillData(frame: trigger), aux: aux)
        }
    }

    // MARK: Saving
    private func save(still: StillData, aux: AuxData) {
        guard isCapturing else { captureInFlight = false; return }
        let index = photoCount + 1
        let base = String(format: "frame_%05d", index)
        photoCount = index
        captureInFlight = false
        setStatus("Keep going around", warn: false)
        flash = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.06) { self.flash = false }

        let K = still.intrinsics, res = still.resolution
        if header["fl_x"] == nil {
            header = [
                "camera_model": "OPENCV", "fl_x": K[0][0], "fl_y": K[1][1], "cx": K[2][0], "cy": K[2][1],
                "w": Int(res.width), "h": Int(res.height), "k1": 0, "k2": 0, "p1": 0, "p2": 0,
                "ply_file_path": "sparse_pc.ply",
                "orientation_note": "Images are in landscape sensor orientation; poses are ARKit (OpenGL/Nerfstudio) camera-to-world."
            ]
        }
        var entry: [String: Any] = [
            "file_path": "images/\(base).jpg",
            "transform_matrix": rows(still.transform),
            "fl_x": K[0][0], "fl_y": K[1][1], "cx": K[2][0], "cy": K[2][1],
            "w": Int(res.width), "h": Int(res.height),
            "timestamp": still.timestamp,
            "exposure_duration": still.exposureDuration,
            "exposure_offset": still.exposureOffset,
            "iso": lockedISO, "locked_shutter": lockedShutter,
            "lens_position": currentLensPosition(),
            "focus_locked": focusLocked,
            "linear_speed": lastSpeed.lin, "angular_speed": lastSpeed.ang,
            "euler_angles": [still.euler.x, still.euler.y, still.euler.z],
            "tracking_state": "normal"
        ]
        if aux.depth != nil {
            entry["depth_file_path"] = "depth/\(base).png"
            entry["confidence_file_path"] = "confidence/\(base).png"
            entry["depth_transform_matrix"] = rows(aux.transform)
            entry["depth_intrinsics"] = [aux.intrinsics[0][0], aux.intrinsics[1][1], aux.intrinsics[2][0], aux.intrinsics[2][1]]
            entry["depth_unit_scale_factor"] = 0.001
        }
        let entryIndex = frames.count
        frames.append(entry)

        pendingWrites += 1
        writeQueue.async { [self] in
            defer { DispatchQueue.main.async { self.pendingWrites -= 1 } }
            let url = dir.appendingPathComponent("images/\(base).jpg")
            let img = CIImage(cvPixelBuffer: still.buffer)
            let cs = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpaceCreateDeviceRGB()
            let opts = [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): jpegQuality]
            if let data = ciContext.jpegRepresentation(of: img, colorSpace: cs, options: opts) { try? data.write(to: url) }
            let sharp = Self.sharpness(still.buffer)
            DispatchQueue.main.async { if entryIndex < self.frames.count { self.frames[entryIndex]["sharpness"] = sharp.isFinite ? sharp : 0 } }

            if let d = aux.depth {
                Self.writePNG16(d.values, w: d.w, h: d.h, to: dir.appendingPathComponent("depth/\(base).png"))
                Self.writePNG8(d.conf, w: d.w, h: d.h, to: dir.appendingPathComponent("confidence/\(base).png"))
            }
            appendPoints(aux.points)
        }
        if index % 10 == 0 { writeOutputs() }
    }

    private func currentLensPosition() -> Float {
        if #available(iOS 16.0, *), let d = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera { return d.lensPosition }
        return -1
    }

    // Points: appended as 15-byte records (xyz float32 + rgb) so a resumed capture keeps them.
    private func appendPoints(_ pts: [ColoredPoint]) {
        guard !pts.isEmpty else { return }
        var data = Data(capacity: pts.count * 15)
        for p in pts {
            withUnsafeBytes(of: p.x) { data.append(contentsOf: $0) }
            withUnsafeBytes(of: p.y) { data.append(contentsOf: $0) }
            withUnsafeBytes(of: p.z) { data.append(contentsOf: $0) }
            data.append(contentsOf: [p.r, p.g, p.b])
        }
        let url = dir.appendingPathComponent("points.bin")
        if let h = try? FileHandle(forWritingTo: url) { h.seekToEndOfFile(); h.write(data); try? h.close() }
        else { try? data.write(to: url) }
        pointsBytes += data.count
        let n = pointsBytes / 15
        DispatchQueue.main.async { self.pointCount = n }
    }

    private func writeOutputs() {
        var json = header
        json["frames"] = frames
        let snapshot = Self.sanitize(json) as? [String: Any] ?? [:]
        let dir = self.dir
        var meta = (try? JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("capture.json")))) as? [String: Any] ?? [:]
        meta["device_model"] = Self.modelIdentifier()
        meta["system"] = UIDevice.current.systemName + " " + UIDevice.current.systemVersion
        meta["video_format"] = "\(Int(config.videoFormat.imageResolution.width))x\(Int(config.videoFormat.imageResolution.height))@\(config.videoFormat.framesPerSecond)"
        meta["high_res_stills"] = supportsHighRes
        meta["lidar_depth"] = depthAvailable
        meta["photo_count"] = frames.count
        meta["trigger"] = ["min_translation_m": minTranslation, "min_rotation_deg": minRotationDeg,
                           "max_angular_speed": maxAngularSpeed, "max_linear_speed": maxLinearSpeed]
        meta = Self.sanitize(meta) as? [String: Any] ?? meta
        writeQueue.async { [pointsBytes] in
            if let d = try? JSONSerialization.data(withJSONObject: snapshot, options: [.prettyPrinted, .sortedKeys]) {
                try? d.write(to: dir.appendingPathComponent("transforms.json"))
            }
            CaptureStore.writeMeta(dir, meta)
            // PLY = header + points.bin
            let n = pointsBytes / 15
            let head = "ply\nformat binary_little_endian 1.0\nelement vertex \(n)\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            var ply = Data(head.utf8)
            if let body = try? Data(contentsOf: dir.appendingPathComponent("points.bin")) { ply.append(body.prefix(n * 15)) }
            try? ply.write(to: dir.appendingPathComponent("sparse_pc.ply"))
        }
    }

    // MARK: Helpers
    private func setStatus(_ s: String, warn: Bool) {
        if status != s { status = s }
        if warning != warn { warning = warn }
    }
    private func position(_ m: simd_float4x4) -> SIMD3<Float> { SIMD3(m.columns.3.x, m.columns.3.y, m.columns.3.z) }
    private func angle(_ a: simd_float4x4, _ b: simd_float4x4) -> Float {
        let d = abs(simd_dot(simd_quatf(a).vector, simd_quatf(b).vector))
        let a = 2 * acos(min(1, max(0, d)))
        return a.isFinite ? a : 0
    }
    private func rows(_ m: simd_float4x4) -> [[Float]] {
        (0..<4).map { r in [m.columns.0[r], m.columns.1[r], m.columns.2[r], m.columns.3[r]] }
    }

    /// JSONSerialization throws an ObjC exception (= crash) on NaN/Infinity. Replace them with 0.
    static func sanitize(_ v: Any) -> Any {
        switch v {
        case let d as [String: Any]: return d.mapValues { sanitize($0) }
        case let a as [Any]: return a.map { sanitize($0) }
        case let f as Float: return f.isFinite ? f : Float(0)
        case let f as Double: return f.isFinite ? f : Double(0)
        default: return v
        }
    }

    static func modelIdentifier() -> String {
        var s = utsname(); uname(&s)
        return withUnsafeBytes(of: &s.machine) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
    }

    /// Variance of the Laplacian on the luma plane (higher = sharper). Stored per frame for filtering on the PC.
    static func sharpness(_ buf: CVPixelBuffer) -> Double {
        CVPixelBufferLockBaseAddress(buf, .readOnly); defer { CVPixelBufferUnlockBaseAddress(buf, .readOnly) }
        guard CVPixelBufferGetPlaneCount(buf) > 0, let base = CVPixelBufferGetBaseAddressOfPlane(buf, 0) else { return 0 }
        let w = CVPixelBufferGetWidthOfPlane(buf, 0), h = CVPixelBufferGetHeightOfPlane(buf, 0)
        let stride = CVPixelBufferGetBytesPerRowOfPlane(buf, 0)
        let p = base.assumingMemoryBound(to: UInt8.self)
        let step = max(2, w / 1000)
        var sum = 0.0, sum2 = 0.0, n = 0.0
        var y = step
        while y < h - step {
            var x = step
            while x < w - step {
                let c = Int(p[y * stride + x])
                let l = Int(p[y * stride + x - step]) + Int(p[y * stride + x + step]) +
                        Int(p[(y - step) * stride + x]) + Int(p[(y + step) * stride + x]) - 4 * c
                let v = Double(l); sum += v; sum2 += v * v; n += 1
                x += step
            }
            y += step
        }
        guard n > 0 else { return 0 }
        let mean = sum / n
        return sum2 / n - mean * mean
    }

    static func writePNG16(_ values: [UInt16], w: Int, h: Int, to url: URL) {
        var be = values.map { $0.bigEndian }
        let data = Data(bytes: &be, count: be.count * 2) as CFData
        guard let provider = CGDataProvider(data: data),
              let img = CGImage(width: w, height: h, bitsPerComponent: 16, bitsPerPixel: 16, bytesPerRow: w * 2,
                                space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(dest, img, nil); CGImageDestinationFinalize(dest)
    }

    static func writePNG8(_ values: [UInt8], w: Int, h: Int, to url: URL) {
        let data = Data(values) as CFData
        guard let provider = CGDataProvider(data: data),
              let img = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: w,
                                space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(dest, img, nil); CGImageDestinationFinalize(dest)
    }
}

// MARK: - Data snapshots (so ARFrames are not retained)

struct ColoredPoint { var x, y, z: Float; var r, g, b: UInt8 }

struct StillData {
    let buffer: CVPixelBuffer
    let transform: simd_float4x4
    let intrinsics: simd_float3x3
    let resolution: CGSize
    let timestamp: TimeInterval
    let exposureDuration: Double
    let exposureOffset: Float
    let euler: SIMD3<Float>
    init(frame: ARFrame) {
        buffer = frame.capturedImage
        transform = frame.camera.transform
        intrinsics = frame.camera.intrinsics
        resolution = frame.camera.imageResolution
        timestamp = frame.timestamp
        exposureDuration = frame.camera.exposureDuration
        exposureOffset = frame.camera.exposureOffset
        euler = frame.camera.eulerAngles
    }
}

/// Depth, colours and points taken from the 60 Hz frame at the moment a photo is triggered.
struct AuxData {
    struct Depth { let values: [UInt16]; let conf: [UInt8]; let w: Int; let h: Int }
    let transform: simd_float4x4
    let intrinsics: simd_float3x3
    let depth: Depth?
    let points: [ColoredPoint]

    init(frame: ARFrame, stride: Int = 4, minDepth: Float = 0.1, maxDepth: Float = 5) {
        transform = frame.camera.transform
        intrinsics = frame.camera.intrinsics
        let img = frame.capturedImage
        CVPixelBufferLockBaseAddress(img, .readOnly); defer { CVPixelBufferUnlockBaseAddress(img, .readOnly) }
        let iw = CVPixelBufferGetWidth(img), ih = CVPixelBufferGetHeight(img)
        let color = ColorSampler(img)
        var pts: [ColoredPoint] = []
        let K = frame.camera.intrinsics
        let fx = K[0][0], fy = K[1][1], cx = K[2][0], cy = K[2][1]
        let T = frame.camera.transform

        if let sd = frame.sceneDepth {
            let dm = sd.depthMap
            CVPixelBufferLockBaseAddress(dm, .readOnly)
            let w = CVPixelBufferGetWidth(dm), h = CVPixelBufferGetHeight(dm)
            let dRow = CVPixelBufferGetBytesPerRow(dm)
            let dBase = CVPixelBufferGetBaseAddress(dm)!
            var vals = [UInt16](repeating: 0, count: w * h)
            var conf = [UInt8](repeating: 0, count: w * h)
            var cBase: UnsafeMutableRawPointer?, cRow = 0
            if let cm = sd.confidenceMap {
                CVPixelBufferLockBaseAddress(cm, .readOnly)
                cBase = CVPixelBufferGetBaseAddress(cm); cRow = CVPixelBufferGetBytesPerRow(cm)
            }
            let sx = Float(iw) / Float(w), sy = Float(ih) / Float(h)
            for y in 0..<h {
                let row = dBase.advanced(by: y * dRow).assumingMemoryBound(to: Float32.self)
                for x in 0..<w {
                    let d = row[x]
                    let c: UInt8 = cBase.map { $0.advanced(by: y * cRow).assumingMemoryBound(to: UInt8.self)[x] } ?? 2
                    vals[y * w + x] = d.isFinite ? UInt16(min(max(d * 1000, 0), 65535)) : 0
                    conf[y * w + x] = c
                    if c >= 2, x % stride == 0, y % stride == 0, d > minDepth, d < maxDepth {
                        let px = (Float(x) + 0.5) * sx, py = (Float(y) + 0.5) * sy
                        let cam = SIMD4<Float>((px - cx) / fx * d, -(py - cy) / fy * d, -d, 1)
                        let wp = T * cam
                        let (r, g, b) = color.rgb(Int(px), Int(py))
                        pts.append(ColoredPoint(x: wp.x, y: wp.y, z: wp.z, r: r, g: g, b: b))
                    }
                }
            }
            if let cm = sd.confidenceMap { CVPixelBufferUnlockBaseAddress(cm, .readOnly) }
            CVPixelBufferUnlockBaseAddress(dm, .readOnly)
            depth = Depth(values: vals, conf: conf, w: w, h: h)
        } else {
            depth = nil
        }

        // ARKit feature points (useful on non-LiDAR phones), coloured by projecting into this frame.
        if let raw = frame.rawFeaturePoints {
            let inv = T.inverse
            for p in raw.points {
                let c = inv * SIMD4<Float>(p, 1)
                guard c.z < -0.05 else { continue }
                let u = fx * (c.x / -c.z) + cx, v = fy * (-c.y / -c.z) + cy
                guard u >= 0, v >= 0, u < Float(iw), v < Float(ih) else { continue }
                let (r, g, b) = color.rgb(Int(u), Int(v))
                pts.append(ColoredPoint(x: p.x, y: p.y, z: p.z, r: r, g: g, b: b))
            }
        }
        points = pts
    }
}

/// Samples RGB from a locked 420 bi-planar (full range) pixel buffer.
struct ColorSampler {
    let y: UnsafeMutablePointer<UInt8>?, uv: UnsafeMutablePointer<UInt8>?
    let yRow: Int, uvRow: Int, w: Int, h: Int
    init(_ buf: CVPixelBuffer) {
        w = CVPixelBufferGetWidth(buf); h = CVPixelBufferGetHeight(buf)
        if CVPixelBufferGetPlaneCount(buf) >= 2 {
            y = CVPixelBufferGetBaseAddressOfPlane(buf, 0)?.assumingMemoryBound(to: UInt8.self)
            uv = CVPixelBufferGetBaseAddressOfPlane(buf, 1)?.assumingMemoryBound(to: UInt8.self)
            yRow = CVPixelBufferGetBytesPerRowOfPlane(buf, 0); uvRow = CVPixelBufferGetBytesPerRowOfPlane(buf, 1)
        } else { y = nil; uv = nil; yRow = 0; uvRow = 0 }
    }
    func rgb(_ x: Int, _ yy: Int) -> (UInt8, UInt8, UInt8) {
        guard let y, let uv, x >= 0, yy >= 0, x < w, yy < h else { return (128, 128, 128) }
        let Y = Float(y[yy * yRow + x])
        let i = (yy / 2) * uvRow + (x / 2) * 2
        let cb = Float(uv[i]) - 128, cr = Float(uv[i + 1]) - 128
        func c(_ v: Float) -> UInt8 { UInt8(min(max(v, 0), 255)) }
        return (c(Y + 1.402 * cr), c(Y - 0.344136 * cb - 0.714136 * cr), c(Y + 1.772 * cb))
    }
}
