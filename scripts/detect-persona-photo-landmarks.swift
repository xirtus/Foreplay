// Run with Swift on macOS. The output contains observations for review, not a
// calibrated fit request or a proposed edit to a character.

import CryptoKit
import Foundation
import ImageIO
import Vision

private struct Observation: Encodable {
    let imageSha256: String
    let width: Int
    let height: Int
    let exifOrientation: UInt32
    let detectorRevision: Int
    let faceConfidence: Float
    let estimatedYawDegrees: Double?
    let estimatedPitchDegrees: Double?
    let estimatedRollDegrees: Double?
    let regions: [String: [[Double?]]]
}

private struct Report: Encodable {
    let schema = "persona.photo-landmark-candidates/1"
    let coordinates = "oriented image pixels, origin upper left"
    let front: Observation
    let profile: Observation
}

private enum LandmarkError: Error, CustomStringConvertible {
    case input(String)
    case detector(String)

    var description: String {
        switch self {
        case .input(let message), .detector(let message): return message
        }
    }
}

private func detect(_ path: String) throws -> Observation {
    let data = try Data(contentsOf: URL(fileURLWithPath: path), options: .mappedIfSafe)
    guard let source = CGImageSourceCreateWithData(data as CFData, nil),
          let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
          let width = properties[kCGImagePropertyPixelWidth] as? Int,
          let height = properties[kCGImagePropertyPixelHeight] as? Int,
          let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
              kCGImageSourceCreateThumbnailFromImageAlways: true,
              kCGImageSourceCreateThumbnailWithTransform: true,
              kCGImageSourceThumbnailMaxPixelSize: max(width, height),
          ] as CFDictionary) else {
        throw LandmarkError.input("Could not decode image at \(path)")
    }
    let rawOrientation = (properties[kCGImagePropertyOrientation] as? NSNumber)?.uint32Value
    let orientation = rawOrientation.flatMap(CGImagePropertyOrientation.init(rawValue:)) ?? .up
    let size = CGSize(width: image.width, height: image.height)

    let request = VNDetectFaceLandmarksRequest()
    request.revision = VNDetectFaceLandmarksRequestRevision3
    try VNImageRequestHandler(cgImage: image).perform([request])
    let faces = request.results ?? []
    guard faces.count == 1, let face = faces.first, let landmarks = face.landmarks else {
        throw LandmarkError.detector("Expected one face with landmarks in \(path), found \(faces.count)")
    }

    let namedRegions: [(String, VNFaceLandmarkRegion2D?)] = [
        ("face_contour", landmarks.faceContour),
        ("left_brow", landmarks.leftEyebrow),
        ("right_brow", landmarks.rightEyebrow),
        ("left_eye", landmarks.leftEye),
        ("right_eye", landmarks.rightEye),
        ("nose", landmarks.nose),
        ("nose_crest", landmarks.noseCrest),
        ("outer_lips", landmarks.outerLips),
        ("inner_lips", landmarks.innerLips),
        ("median_line", landmarks.medianLine),
    ]
    // Keep the detector's point indices stable. A point outside the oriented
    // image is represented as [null, null], so it cannot be mistaken for an
    // observed point on the edge of the crop.
    var regions: [String: [[Double?]]] = [:]
    for (name, region) in namedRegions {
        guard let region = region else { continue }
        regions[name] = region.pointsInImage(imageSize: size).map { point in
            let x = Double(point.x)
            let y = Double(size.height - point.y)
            guard (0..<Double(size.width)).contains(x), (0..<Double(size.height)).contains(y) else {
                return [nil, nil]
            }
            return [x, y]
        }
    }
    return Observation(
        imageSha256: SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined(),
        width: Int(size.width),
        height: Int(size.height),
        exifOrientation: orientation.rawValue,
        detectorRevision: request.revision,
        faceConfidence: face.confidence,
        estimatedYawDegrees: face.yaw.map { $0.doubleValue * 180 / .pi },
        estimatedPitchDegrees: face.pitch.map { $0.doubleValue * 180 / .pi },
        estimatedRollDegrees: face.roll.map { $0.doubleValue * 180 / .pi },
        regions: regions
    )
}

do {
    let arguments = CommandLine.arguments
    guard arguments.count == 3 else {
        throw LandmarkError.input("Usage: swift scripts/detect-persona-photo-landmarks.swift FRONT PROFILE")
    }
    let front = try detect(arguments[1])
    let profile = try detect(arguments[2])
    guard front.imageSha256 != profile.imageSha256 else {
        throw LandmarkError.input("Front and profile must be two different images")
    }
    let report = Report(front: front, profile: profile)
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try FileHandle.standardOutput.write(contentsOf: encoder.encode(report) + Data([10]))
} catch {
    FileHandle.standardError.write(Data("\(error)\n".utf8))
    exit(1)
}
