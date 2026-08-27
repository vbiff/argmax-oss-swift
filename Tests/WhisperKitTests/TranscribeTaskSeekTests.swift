//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2024 Argmax, Inc. All rights reserved.

import AVFoundation
import CoreML
@testable import WhisperKit
import XCTest

final class TranscribeTaskSeekTests: XCTestCase {
    func testWordAlignmentEndKeepsUndecodedTailInNextWindow() async throws {
        let windowSamples = 30 * WhisperKit.sampleRate
        let segmentSeeker = AlignmentShorteningSegmentSeeker()
        let tokenizer = CustomTokenizer(specialTokenBegin: 1_000)
        let textDecoder = ScriptedWindowTextDecoder(tokenizer: tokenizer)
        let task = TranscribeTask(
            currentTimings: TranscriptionTimings(),
            progress: Progress(),
            audioProcessor: AudioProcessor(),
            audioEncoder: PassthroughAudioEncoder(),
            featureExtractor: FixedWindowFeatureExtractor(windowSamples: windowSamples),
            segmentSeeker: segmentSeeker,
            textDecoder: textDecoder,
            tokenizer: tokenizer
        )
        let options = DecodingOptions(
            language: "en",
            temperatureFallbackCount: 0,
            usePrefillPrompt: false,
            detectLanguage: false,
            wordTimestamps: true
        )

        let result = try await task.run(
            audioArray: Array(repeating: 0, count: windowSamples),
            decodeOptions: options
        )

        XCTAssertEqual(result.segments.map(\.text), ["head", "tail"])
    }
}

private struct FixedWindowFeatureExtractor: FeatureExtracting {
    let melCount: Int? = 1
    let windowSamples: Int?

    init(windowSamples: Int) {
        self.windowSamples = windowSamples
    }

    func logMelSpectrogram(
        fromAudio _: any AudioProcessorOutputType
    ) async throws -> (any FeatureExtractorOutputType)? {
        try MLMultiArray(shape: [1], dataType: .float32)
    }
}

private struct PassthroughAudioEncoder: AudioEncoding {
    let embedSize: Int? = 1

    func encodeFeatures(
        _: any FeatureExtractorOutputType
    ) async throws -> (any AudioEncoderOutputType)? {
        try MLMultiArray(shape: [1], dataType: .float32)
    }
}

private final class ScriptedWindowTextDecoder: TextDecoding {
    var tokenizer: WhisperTokenizer?
    var isModelMultilingual = false
    let supportsWordTimestamps = true
    let logitsSize: Int? = 16
    var logitsFilters: [any LogitsFiltering]?
    let kvCacheEmbedDim: Int? = 1
    let kvCacheMaxSequenceLength: Int? = Constants.maxTokenContext
    let windowSize: Int? = 1
    let embedSize: Int? = 1

    init(tokenizer: WhisperTokenizer) {
        self.tokenizer = tokenizer
    }

    func predictLogits(_: any TextDecoderInputType) async throws -> TextDecoderOutputType? {
        nil
    }

    func decodeText(
        from _: any AudioEncoderOutputType,
        using _: any DecodingInputsType,
        sampler _: TokenSampling,
        options _: DecodingOptions,
        callback _: TranscriptionCallback?
    ) async throws -> DecodingResult {
        let alignmentWeights = try MLMultiArray(shape: [1], dataType: .float32)
        return DecodingResult(
            language: "en",
            languageProbs: ["en": 1],
            tokens: [11],
            tokenLogProbs: [[11: 0]],
            text: "decoded",
            avgLogProb: 0,
            noSpeechProb: 0,
            temperature: 0,
            compressionRatio: 1,
            cache: DecodingCache(alignmentWeights: alignmentWeights)
        )
    }

    func detectLanguage(
        from _: any AudioEncoderOutputType,
        using _: any DecodingInputsType,
        sampler _: TokenSampling,
        options _: DecodingOptions,
        temperature _: FloatType
    ) async throws -> DecodingResult {
        .emptyResults
    }
}

private final class AlignmentShorteningSegmentSeeker: SegmentSeeking {
    func findSeekPointAndSegments(
        decodingResult _: DecodingResult,
        options _: DecodingOptions,
        allSegmentsCount: Int,
        currentSeek: Int,
        segmentSize: Int,
        sampleRate: Int,
        timeToken _: Int,
        specialToken _: Int,
        tokenizer _: WhisperTokenizer
    ) -> (Int, [TranscriptionSegment]?) {
        let start = Float(currentSeek) / Float(sampleRate)
        let end = Float(currentSeek + segmentSize) / Float(sampleRate)
        let text = currentSeek == 0 ? "head" : "tail"
        let segment = TranscriptionSegment(
            id: allSegmentsCount,
            seek: currentSeek,
            start: start,
            end: end,
            text: text,
            tokens: [11]
        )
        return (currentSeek + segmentSize, [segment])
    }

    func addWordTimestamps(
        segments: [TranscriptionSegment],
        alignmentWeights _: MLMultiArray,
        tokenizer _: WhisperTokenizer,
        seek: Int,
        segmentSize _: Int,
        prependPunctuations _: String,
        appendPunctuations _: String,
        lastSpeechTimestamp _: Float,
        options _: DecodingOptions,
        timings _: TranscriptionTimings
    ) throws -> [TranscriptionSegment]? {
        var aligned = segments
        aligned[0].end = seek == 0 ? 15 : 30
        return aligned
    }
}
