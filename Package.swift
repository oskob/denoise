// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "Denoise",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "NeatDenoise", targets: ["NeatDenoise"]),
        .executable(name: "dncli", targets: ["dncli"]),
    ],
    targets: [
        .target(name: "DenoiseCore", swiftSettings: [.unsafeFlags(["-Ounchecked"])]),
        .executableTarget(name: "NeatDenoise", dependencies: ["DenoiseCore"]),
        .executableTarget(name: "dncli", dependencies: ["DenoiseCore"]),
    ],
    swiftLanguageModes: [.v5]
)
