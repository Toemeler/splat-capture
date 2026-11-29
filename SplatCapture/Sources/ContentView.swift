import SwiftUI
import ARKit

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

struct ContentView: View {
    @StateObject private var engine = CaptureEngine()

    var body: some View {
        ZStack {
            ARPreview(session: engine.session).ignoresSafeArea()
            VStack {
                VStack(spacing: 4) {
                    Text("\(engine.photoCount) photos")
                        .font(.system(size: 34, weight: .bold, design: .rounded))
                    Text(engine.status).font(.headline)
                        .foregroundColor(engine.warning ? .orange : .white)
                    Text(engine.cameraInfo).font(.caption).opacity(0.8)
                }
                .padding(12)
                .background(.black.opacity(0.55))
                .cornerRadius(14)
                .padding(.top, 12)

                Spacer()

                Button(action: { engine.isCapturing ? engine.stop() : engine.start() }) {
                    ZStack {
                        Circle().stroke(.white, lineWidth: 5).frame(width: 86, height: 86)
                        if engine.isCapturing {
                            RoundedRectangle(cornerRadius: 8).fill(.red).frame(width: 36, height: 36)
                        } else {
                            Circle().fill(.red).frame(width: 70, height: 70)
                        }
                    }
                }
                .padding(.bottom, 40)
            }
            .foregroundColor(.white)

            if engine.flash {
                Color.white.opacity(0.25).ignoresSafeArea().allowsHitTesting(false)
            }
        }
        .onAppear { engine.startPreview() }
        .statusBarHidden()
    }
}
