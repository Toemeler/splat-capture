import Foundation
import UIKit

struct CaptureInfo: Identifiable, Hashable {
    let id: String          // folder name
    let url: URL
    var name: String
    var created: Date
    var photoCount: Int
    var thumbnail: URL?
}

/// All captures live in Documents/capture_<date>/ (visible in the Files app and pullable over Wi-Fi).
final class CaptureStore: ObservableObject {
    @Published var captures: [CaptureInfo] = []

    static let root = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]

    init() { reload() }

    func reload() {
        let fm = FileManager.default
        let dirs = (try? fm.contentsOfDirectory(at: Self.root, includingPropertiesForKeys: nil)) ?? []
        captures = dirs.filter { $0.lastPathComponent.hasPrefix("capture_") }.map { Self.load($0) }
            .sorted { $0.created > $1.created }
    }

    static func load(_ url: URL) -> CaptureInfo {
        let meta = (try? JSONSerialization.jsonObject(with: Data(contentsOf: url.appendingPathComponent("capture.json")))) as? [String: Any] ?? [:]
        let images = url.appendingPathComponent("images")
        let files = ((try? FileManager.default.contentsOfDirectory(atPath: images.path)) ?? []).filter { $0.hasSuffix(".jpg") }.sorted()
        let created = (meta["created"] as? Double).map { Date(timeIntervalSince1970: $0) }
            ?? ((try? FileManager.default.attributesOfItem(atPath: url.path)[.creationDate]) as? Date) ?? Date()
        return CaptureInfo(id: url.lastPathComponent, url: url,
                           name: meta["name"] as? String ?? url.lastPathComponent,
                           created: created, photoCount: files.count,
                           thumbnail: files.first.map { images.appendingPathComponent($0) })
    }

    func create() -> CaptureInfo {
        let fmt = DateFormatter(); fmt.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        let now = Date()
        let url = Self.root.appendingPathComponent("capture_\(fmt.string(from: now))", isDirectory: true)
        try? FileManager.default.createDirectory(at: url.appendingPathComponent("images"), withIntermediateDirectories: true)
        let display = DateFormatter(); display.dateStyle = .medium; display.timeStyle = .short
        Self.writeMeta(url, ["name": "Splat \(display.string(from: now))", "created": now.timeIntervalSince1970])
        reload()
        return Self.load(url)
    }

    func rename(_ c: CaptureInfo, to name: String) {
        var meta = (try? JSONSerialization.jsonObject(with: Data(contentsOf: c.url.appendingPathComponent("capture.json")))) as? [String: Any] ?? [:]
        meta["name"] = name
        Self.writeMeta(c.url, meta)
        reload()
    }

    func delete(_ c: CaptureInfo) {
        try? FileManager.default.removeItem(at: c.url)
        reload()
    }

    static func writeMeta(_ url: URL, _ meta: [String: Any]) {
        if let d = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]) {
            try? d.write(to: url.appendingPathComponent("capture.json"))
        }
    }
}
