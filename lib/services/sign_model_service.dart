import 'dart:convert';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:tflite_flutter/tflite_flutter.dart';

// CPU threads for the sign model (validated in plugin_test).
const int kSignCpuThreads = 4;

// v6 sign models (small GRU + hand-shape normalisation) only partly fit the GPU delegate
// (about 168 of 1123 ops in 3 pieces), so CPU is usually faster and more exact.
// Set true to try the GPU delegate again.
const bool kSignUseGpu = false;

class SignModelService {
  Interpreter? _interpreter;
  List<String> _labels = [];
  bool _loaded = false;
  bool _isGpu = false; // 🆕 tracks GPU success

  bool get isLoaded => _loaded;
  bool get isGpu => _isGpu; // 🆕 expose to UI
  List<String> get labels => _labels;

  static const int numFrames = 30;
  static const int numFeatures = 252;

  Future<void> load() async {
    if (_loaded) return;
    final labelsJson = await rootBundle.loadString('assets/models/labels.json');
    _labels = List<String>.from(jsonDecode(labelsJson));
    final modelData = await rootBundle.load('assets/models/sign_model.tflite');

    // ── Try GPU (if enabled), fallback to CPU ──
    bool gpuOk = false;
    if (kSignUseGpu) {
      try {
        final options = InterpreterOptions();
        options.addDelegate(GpuDelegateV2());
        debugPrint('⏳ SIGN-MODEL: Attempting GPU Delegate...');

        _interpreter = Interpreter.fromBuffer(
          modelData.buffer.asUint8List(),
          options: options,
        );
        _isGpu = true;
        gpuOk = true;
        debugPrint('✅ SIGN-MODEL: GPU Delegate enabled');
      } catch (e) {
        debugPrint('⚠️ SIGN-MODEL: GPU failed. Falling back to CPU...');
      }
    }

    if (!gpuOk) {
      final cpuOptions = InterpreterOptions();
      if (kSignCpuThreads > 0) cpuOptions.threads = kSignCpuThreads;
      _interpreter = Interpreter.fromBuffer(
        modelData.buffer.asUint8List(),
        options: cpuOptions,
      );
      _isGpu = false;
      debugPrint('✅ SIGN-MODEL: Loaded on CPU ($kSignCpuThreads threads)');
    }

    _interpreter!.allocateTensors();
    debugPrint(
      '📊 SIGN-MODEL: ${_labels.length} labels loaded (last: ${_labels.last})',
    );
    _loaded = true;
  }

  (String, double, List<double>)? predict(List<List<double>> sequence) {
    if (!_loaded) return null;
    if (sequence.length != numFrames) return null;

    try {
      final in0 = _interpreter!.getInputTensor(0);
      final out0 = _interpreter!.getOutputTensor(0);

      final input = sequence.reshape([1, numFrames, numFeatures]);
      in0.setTo(input);
      _interpreter!.invoke();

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
      return (_labels[bestIdx], bestProb, probs);
    } catch (e) {
      return null;
    }
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _loaded = false;
  }
}
