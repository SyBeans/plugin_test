import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:tflite_flutter/tflite_flutter.dart';

// Which emotion model file to load. To compare versions, copy the file into assets/models/
// (make sure pubspec.yaml includes it) and change only this name:
//   'assets/models/emotion_model.tflite'               current v12.4
//   'assets/models/emotion_model_v12_4_fp16.tflite'    fp16 weights (half the size)
//   'assets/models/emotion_model_v12_4_dynint8.tflite' int8 weights (a quarter of the size)
const String kEmotionAsset = 'assets/models/emotion_model.tflite';

// GPU delegate: the emotion model fails on it and falls back to CPU anyway (and a partly
// accepted graph can give wrong results, like the sign model did). false = CPU only.
const bool kEmotionUseGpu = false;

// CPU threads. 0 = untouched default (what the app used so far). The sign model uses 4.
const int kEmotionCpuThreads = 4;

class EmotionModelService {
  Interpreter? _interpreter;
  bool _loaded = false;
  bool _isGpu = false;

  static const int imgSize = 48;
  static const int numLandmarks = 936;
  static const int numEngineered = 26; // 🆕 v12.3
  static const int numClasses = 4;

  static const List<String> classNames = [
    'Positive',
    'Negative',
    'Surprise',
    'Neutral',
  ];

  bool get isLoaded => _loaded;
  bool get isGpu => _isGpu;

  Future<void> load() async {
    if (_loaded) return;
    final modelData = await rootBundle.load(kEmotionAsset);
    debugPrint('📦 EMO-MODEL: loading $kEmotionAsset');

    bool gpuOk = false;
    if (kEmotionUseGpu) {
      try {
        final options = InterpreterOptions();
        options.addDelegate(GpuDelegateV2());
        debugPrint('⏳ EMO-MODEL: Attempting GPU Delegate...');

        _interpreter = Interpreter.fromBuffer(
          modelData.buffer.asUint8List(),
          options: options,
        );
        _isGpu = true;
        gpuOk = true;
        debugPrint('✅ EMO-MODEL: GPU Delegate enabled');
      } catch (e) {
        debugPrint('⚠️ EMO-MODEL: GPU failed. Falling back to CPU...');
      }
    }

    if (!gpuOk) {
      final cpuOptions = InterpreterOptions();
      if (kEmotionCpuThreads > 0) cpuOptions.threads = kEmotionCpuThreads;
      _interpreter = Interpreter.fromBuffer(
        modelData.buffer.asUint8List(),
        options: cpuOptions,
      );
      _isGpu = false;
      debugPrint(
        '✅ EMO-MODEL: Loaded on CPU '
        '(${kEmotionCpuThreads > 0 ? "$kEmotionCpuThreads threads" : "default threads"})',
      );
    }

    _interpreter!.allocateTensors();

    // Sanity check — the emotion model must have 3 inputs (image, landmarks, engineered)
    final inCount = _interpreter!.getInputTensors().length;
    debugPrint('📊 EMO-MODEL: $inCount inputs detected');
    if (inCount != 3) {
      throw StateError(
        'Emotion model has $inCount inputs — expected 3 (image, landmarks, engineered). '
        'Wrong file in $kEmotionAsset?',
      );
    }

    _loaded = true;
  }

  /// 3-input predict for v12.3:
  ///   image       : 48×48 grayscale, length 2304, values 0..1
  ///   landmarks   : 936 face landmarks (x,y pairs, already rotated/mirrored)
  ///   engineered  : 26 features from engineeredFeatures()
  ///
  /// Returns (label, topProb, allProbs). No post-softmax weighting —
  /// v12.3 was trained with class weights at training time only.
  (String, double, List<double>)? predict(
    List<double> image,
    List<double> landmarks,
    List<double> engineered, // 🆕
  ) {
    final interp = _interpreter;
    if (!_loaded || interp == null) return null;
    if (image.length != imgSize * imgSize) return null;
    if (landmarks.length != numLandmarks) return null;
    if (engineered.length != numEngineered) return null;

    try {
      final in0 = interp.getInputTensor(0); // image
      final in1 = interp.getInputTensor(1); // landmarks
      final in2 = interp.getInputTensor(2); // engineered 🆕
      final out0 = interp.getOutputTensor(0);

      in0.setTo(image.reshape([1, imgSize, imgSize, 1]));
      in1.setTo(landmarks.reshape([1, numLandmarks]));
      in2.setTo(engineered.reshape([1, numEngineered])); // 🆕

      interp.invoke();

      final outData = out0.data;
      final probs = List<double>.from(
        outData.buffer.asFloat32List(
          outData.offsetInBytes,
          outData.lengthInBytes ~/ 4,
        ),
      );

      int bestIdx = 0;
      double bestProb = probs[0];
      for (int i = 1; i < probs.length; i++) {
        if (probs[i] > bestProb) {
          bestProb = probs[i];
          bestIdx = i;
        }
      }
      return (classNames[bestIdx], bestProb, probs);
    } catch (e) {
      debugPrint('EMO-PRED error: $e');
      return null;
    }
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _loaded = false;
  }
}
