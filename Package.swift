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
        // LibRaw 0.22.3 (CDDL / LGPL 2.1, see Sources/CLibRaw/LibRaw), for the Bayer data of RAW stills.
        .target(name: "CLibRaw",
                exclude: ["LibRaw/LICENSE.CDDL", "LibRaw/LICENSE.LGPL", "LibRaw/COPYRIGHT", "LibRaw/README.md",
                          "LibRaw/src/postprocessing/postprocessing_ph.cpp", "LibRaw/src/preprocessing/preprocessing_ph.cpp",
                          "LibRaw/src/write/write_ph.cpp"],
                publicHeadersPath: "include",
                cxxSettings: [.headerSearchPath("LibRaw"), .define("LIBRAW_NOTHREADS"), .unsafeFlags(["-w", "-O2"])],
                linkerSettings: [.linkedLibrary("c++")]),
        .target(name: "DenoiseCore", dependencies: ["CLibRaw"], swiftSettings: [.unsafeFlags(["-Ounchecked"])]),
        .executableTarget(name: "NeatDenoise", dependencies: ["DenoiseCore"]),
        .executableTarget(name: "dncli", dependencies: ["DenoiseCore"]),
    ],
    swiftLanguageModes: [.v5],
    cxxLanguageStandard: .cxx14
)
