import SwiftUI
import ARKit

// MARK: - Library (menu)

struct ContentView: View {
    @StateObject private var store = CaptureStore()
    @State private var active: CaptureInfo?
    @State private var renaming: CaptureInfo?
    @State private var newName = ""
    @State private var deleting: CaptureInfo?

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Button {
                        active = store.create()
                    } label: {
                        Label("New splat capture", systemImage: "plus.circle.fill").font(.headline)
                    }
                }
                Section("Captures") {
                    if store.captures.isEmpty {
                        Text("No captures yet").foregroundColor(.secondary)
                    }
                    ForEach(store.captures) { c in
                        HStack(spacing: 12) {
                            Thumb(url: c.thumbnail)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(c.name).font(.headline)
                                Text("\(c.photoCount) photos · \(c.created.formatted(date: .abbreviated, time: .shortened))")
                                    .font(.caption).foregroundColor(.secondary)
                            }
                            Spacer()
                            Image(systemName: "camera.fill").foregroundColor(.accentColor)
                        }
                        .contentShape(Rectangle())
                        .onTapGesture { active = c }
                        .swipeActions {
                            Button(role: .destructive) { deleting = c } label: { Label("Delete", systemImage: "trash") }
                            Button { newName = c.name; renaming = c } label: { Label("Rename", systemImage: "pencil") }.tint(.blue)
                        }
                        .contextMenu {
                            Button("Continue capturing") { active = c }
                            Button("Rename") { newName = c.name; renaming = c }
                            Button("Delete", role: .destructive) { deleting = c }
                        }
                    }
                }
            }
            .navigationTitle("SplatCapture")
            .refreshable { store.reload() }
        }
        .fullScreenCover(item: $active, onDismiss: { store.reload() }) { c in
            CaptureView(capture: c)
        }
        .alert("Rename capture", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
            TextField("Name", text: $newName)
            Button("Save") { if let r = renaming { store.rename(r, to: newName) }; renaming = nil }
            Button("Cancel", role: .cancel) { renaming = nil }
        }
        .confirmationDialog("Delete this capture and all its photos?",
                            isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } }),
                            titleVisibility: .visible) {
            Button("Delete", role: .destructive) { if let d = deleting { store.delete(d) }; deleting = nil }
        }
    }
}

struct Thumb: View {
    let url: URL?
    var body: some View {
        Group {
            if let url, let img = UIImage(contentsOfFile: url.path)?.preparingThumbnail(of: CGSize(width: 120, height: 90)) {
                Image(uiImage: img).resizable().scaledToFill()
            } else {
                Color.gray.opacity(0.3).overlay(Image(systemName: "cube.transparent").foregroundColor(.secondary))
            }
        }
        .frame(width: 60, height: 60).clipShape(RoundedRectangle(cornerRadius: 8))
    }
}

// MARK: - Capture screen

struct ARPreview: UIViewRepresentable {
    let session: ARSession
    func makeUIView(context: Context) -> ARSCNView {
        let v = ARSCNView()
        v.session = session
        v.automaticallyUpdatesLighting = false
        v.debugOptions = [.showFeaturePoints]
        return v
    }
    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}

struct CaptureView: View {
    let capture: CaptureInfo
    @StateObject private var engine: CaptureEngine
    @Environment(\.dismiss) private var dismiss

    init(capture: CaptureInfo) {
        self.capture = capture
        _engine = StateObject(wrappedValue: CaptureEngine(directory: capture.url))
    }

    var body: some View {
        GeometryReader { geo in
            ZStack {
                Color.clear.onAppear { engine.setViewSize(geo.size) }
                ARPreview(session: engine.session).ignoresSafeArea()
                    .gesture(SpatialTapGesture().onEnded { e in
                        engine.focus(at: e.location, in: geo.size)
                    })

                if let p = engine.focusScreenPoint {
                    FocusReticle(locked: engine.focusLocked, focusing: engine.focusing)
                        .position(p).allowsHitTesting(false)
                }

                VStack {
                    HStack(alignment: .top) {
                        Button {
                            engine.finish(); dismiss()
                        } label: {
                            Image(systemName: "chevron.left").font(.title2.bold())
                                .padding(12).background(.black.opacity(0.55)).clipShape(Circle())
                        }
                        .disabled(engine.isCapturing)
                        .opacity(engine.isCapturing ? 0.3 : 1)
                        Spacer()
                        VStack(spacing: 4) {
                            Text("\(engine.photoCount) photos")
                                .font(.system(size: 30, weight: .bold, design: .rounded))
                            Text(engine.status).font(.headline)
                                .foregroundColor(engine.warning ? .orange : .white)
                            Text(engine.cameraInfo).font(.caption).opacity(0.85)
                            if engine.depthAvailable { Text("LiDAR depth ✓ · \(engine.pointCount) pts").font(.caption2).opacity(0.85) }
                        }
                        .padding(10).background(.black.opacity(0.55)).cornerRadius(14)
                        Spacer()
                        Color.clear.frame(width: 48, height: 48)
                    }
                    .padding(.horizontal).padding(.top, 8)

                    Spacer()
                    Text(engine.focusLocked ? "Focus follows the object · tap to change" : "Tap the object to focus").font(.footnote).padding(6)
                        .background(.black.opacity(0.4)).cornerRadius(8)
                    Button(action: { engine.isCapturing ? engine.pause() : engine.record() }) {
                        ZStack {
                            Circle().stroke(.white, lineWidth: 5).frame(width: 86, height: 86)
                            if engine.isCapturing {
                                RoundedRectangle(cornerRadius: 8).fill(.red).frame(width: 36, height: 36)
                            } else {
                                Circle().fill(.red).frame(width: 70, height: 70)
                            }
                        }
                    }
                    .padding(.bottom, 36)
                }
                .foregroundColor(.white)

                if engine.flash { Color.white.opacity(0.25).ignoresSafeArea().allowsHitTesting(false) }
            }
        }
        .onAppear { engine.startSession() }
        .onDisappear { engine.finish(); engine.session.pause() }
        .statusBarHidden()
    }
}

struct FocusReticle: View {
    let locked: Bool
    let focusing: Bool
    var body: some View {
        let c: Color = focusing ? .white : (locked ? .yellow : .white.opacity(0.6))
        RoundedRectangle(cornerRadius: 4)
            .stroke(c, lineWidth: 2)
            .frame(width: focusing ? 90 : 70, height: focusing ? 90 : 70)
            .overlay(Circle().fill(c).frame(width: 6, height: 6))
            .overlay(Text(focusing ? "AF…" : (locked ? "AF-L" : "AF")).font(.caption2.bold()).foregroundColor(c).offset(y: -52))
    }
}
