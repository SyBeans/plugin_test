import 'dart:async';
import 'dart:io';
import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;
import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:permission_handler/permission_handler.dart';
import 'package:face_detection_tflite/face_detection_tflite.dart';
import 'package:hand_landmarker/hand_landmarker.dart';
import 'package:path_provider/path_provider.dart';
import 'package:share_plus/share_plus.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'services/sign_model_service.dart';
import 'services/emotion_model_service.dart';
import 'services/engineered_features.dart'; // 🆕 v12.3

const bool kSwapDims = true;
const bool kUseContain = false;
const double kOffsetShiftX = 0.0;
const double kOffsetShiftY = 0.0;
const double kHandScale = 1.0;
const double kFaceDotRadius = 3.0;
const double kHandTipRadius = 4.0;
const double kHandJointRadius = 1.8;
const double kFaceDotOpacity = 0.85;
const bool kShowDebugFrame = false;
const int kBackRotationMode = 1;

const double kMinHandSpanFront = 0.12;
const double kMinHandSpanBack = 0.04;

const int kSignFeaturesPerFrame = 126;
const double kSignMinConfidence = 0.45;
const double kSignBufferSeconds = 4.0;
const int kSignMinFramesToPredict = 8;
const int kSignMotionHistoryLen = 10;
const double kSignMotionStartThreshold = 0.015;
const int kSignPredictEveryNFrames = 2;
const int kSignVoteWindow = 6;
const int kSignStableVoteCount = 4;
const double kSignCooldownSeconds = 1.0;
const int kSignHandDropDelay = 6;
const bool kDebugSignOrientation = false;

const String kRestClassName = "REST";

const double kEmotionMinConfidence = 0.40;
const int kEmotionSmoothingLen = 8;
const int kDefaultResolutionIndex = 0;

const double kFullHandMinFps = 20.0;

const int kUIThrottleMs = 80;
const int kSignSkipEmotionBufferThreshold = 4;

const bool kInlineFaceCrop = true;
const bool kRepaintBoundary = true;
const bool kGhostFilter = true;
const double kHandDetectionConfidence = 0.45;
const double kGhostMinSpan = 0.03;
const double kGhostMinRatio = 0.5;
const double kGhostMaxRatio = 2.0;
const int kGhostConfirmFrames = 3;

const bool kMirrorBackCameraHands = false;

const double kBackCamZoom = 1.0;
const List<double> kBackCamZoomSteps = [1.0, 1.3, 1.5, 1.8, 2.2, 2.6, 3.0];

const double kFrontFovDeg = 55.0;
const double kBackFovDeg = 70.0;

const bool kLogHandSpan = true;

String _displayLabel(String raw) => raw.replaceAll('_', ' ');

class Landmark {
  final double x, y, z;
  Landmark(double? x, double? y, double? z)
    : x = x ?? 0.0,
      y = y ?? 0.0,
      z = z ?? 0.0;
}

class FrameResult {
  final List<Landmark> faceLandmarks;
  final List<Landmark> handLandmarks;
  final int inferenceTimeMs;
  FrameResult({
    required this.faceLandmarks,
    required this.handLandmarks,
    required this.inferenceTimeMs,
  });
}

class ResolutionOption {
  final String label;
  final ResolutionPreset preset;
  final IconData icon;
  const ResolutionOption(this.label, this.preset, this.icon);
}

const List<ResolutionOption> kResolutionOptions = [
  ResolutionOption('LOW', ResolutionPreset.low, Icons.sd_card_outlined),
  ResolutionOption('MED', ResolutionPreset.medium, Icons.sd_card),
  ResolutionOption('HIGH', ResolutionPreset.high, Icons.sd_card_alert_outlined),
];

List<double> _extractFaceCropInBackground(Map<String, dynamic> data) {
  final Uint8List bytes = data['bytes'];
  final int width = data['width'];
  final int height = data['height'];
  final int rowStride = data['rowStride'];
  final int pixelStride = data['pixelStride'];
  final double x0 = data['x0'];
  final double x1 = data['x1'];
  final double y0 = data['y0'];
  final double y1 = data['y1'];
  final bool isFrontCamera = data['isFrontCamera'];

  final raw = List<double>.filled(48 * 48, 0.0);
  for (int yy = 0; yy < 48; yy++) {
    for (int xx = 0; xx < 48; xx++) {
      final px = x0 + (xx / 48.0) * (x1 - x0);
      final py = y0 + (yy / 48.0) * (y1 - y0);
      double rawX, rawY;
      if (isFrontCamera) {
        rawX = 1.0 - py;
        rawY = px;
      } else {
        rawX = py;
        rawY = 1.0 - px;
      }
      final srcX = (rawX * width).toInt().clamp(0, width - 1);
      final srcY = (rawY * height).toInt().clamp(0, height - 1);
      final idx = srcY * rowStride + srcX * pixelStride;
      if (idx >= 0 && idx < bytes.length) {
        raw[yy * 48 + xx] = bytes[idx] / 255.0;
      }
    }
  }
  return raw;
}

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final cameras = await availableCameras();
  runApp(MyApp(cameras: cameras));
}

class MyApp extends StatelessWidget {
  final List<CameraDescription> cameras;
  const MyApp({super.key, required this.cameras});
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Plugin Test',
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.blue),
      ),
      home: CameraScreen(cameras: cameras),
    );
  }
}

class CameraScreen extends StatefulWidget {
  final List<CameraDescription> cameras;
  const CameraScreen({super.key, required this.cameras});
  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen> {
  CameraController? _controller;
  FaceDetector? _faceDetector;
  HandLandmarkerPlugin? _handPlugin;
  StreamSubscription<List<Hand>>? _handSub;
  bool _isDetecting = false;
  bool _showOverlay = true;
  FrameResult? _lastResult;
  int _frameCount = 0;
  double _fps = 0;
  bool get _showFullHandPts => _fps >= kFullHandMinFps;
  int _lastFpsTime = DateTime.now().millisecondsSinceEpoch;
  int _framesSinceFps = 0;
  List<Landmark> _lastHandLandmarks = [];
  List<Landmark> _lastFaceLandmarks = [];
  int _frameSkipCounter = 0;
  double _lastHandSpan = 0;
  bool _handTooSmall = false;
  int _processFrameCounter = 0;

  int _lastUIUpdateMs = 0;

  int _secondOkStreak = 0;
  int _secondMissStreak = 0;
  bool _secondHandActive = false;
  int _ghostRejectedCount = 0;
  int _lastSignMs = 0;
  int _lastEmoPredictMs = 0;
  int _lastEmoTotalMs = 0;

  bool _debugExpanded = false;

  late CameraDescription _currentCamera;
  int _cameraIndex = 0;
  bool _isSwitching = false;
  int _resIndex = kDefaultResolutionIndex;

  bool get _isFrontCamera =>
      _currentCamera.lensDirection == CameraLensDirection.front;

  String _sensorOrientation = '?';
  String _previewSize = '?';
  String _frameSize = '?';

  double _backZoom = kBackCamZoom;
  bool _mirrorBack = kMirrorBackCameraHands;
  String _zoomInfo = '—';
  double _zoomNow = 1.0;
  double _minZoom = 1.0;
  double _maxZoom = 1.0;

  double _fovEffectiveDeg = 0.0;
  double _fovNativeDeg = 0.0;

  double _spanNow = 0.0;

  final SignModelService _signService = SignModelService();
  final EmotionModelService _emotionService = EmotionModelService();
  bool _modelsReady = false;

  bool _signUsesGpu = false;
  bool _emotionUsesGpu = false;

  final List<MapEntry<int, List<double>>> _signBuffer = [];
  List<double>? _lastSignPositions;
  final List<double> _signMotionHistory = [];
  bool _signActive = false;
  int _signNoHandFrames = 0;
  int _signPredictCounter = 0;
  int _signCooldownUntil = 0;
  final List<String> _signVoteBuffer = [];

  String _lastSign = '—';
  double _lastSignConf = 0.0;
  final List<String> _sentenceBuffer = [];
  String _bufferState = 'idle';
  int _restBlockedCount = 0;
  int _restWeakCount = 0;

  int _emotionFrameCounter = 0;
  String _lastEmotion = '—';
  double _lastEmotionConf = 0.0;
  String? _emotionError;
  double _lastCropMean = 0.0;
  double _lastLmMean = 0.0;
  bool _emotionInFlight = false;
  bool _emotionOn = true;
  final List<String> _emotionVoteBuffer = [];

  int _cropRotation = 0;
  List<double> _lastEmotionProbs = [0, 0, 0, 0];
  List<double> _lastSignProbs = [];
  double _lastMotion = 0.0;
  double _signBufSpan = 0.0;

  // 🆕 DATA COLLECTION state
  String _recordLabel = 'GOOD_JOB';
  bool _recordAutoArm = false;
  bool _emotionWasOnBeforeArm = true;
  int _recordClipCounter = 0;
  final Map<String, int> _recordCounts = {};
  final TextEditingController _memberController = TextEditingController(
    text: 'unknown',
  );
  String _memberName = 'unknown';
  final Map<String, File> _captureFiles = {};
  Future<void> _writeChain = Future.value();
  bool _confirmBeforeSave = true;
  List<List<double>>? _pendingSequence;
  String? _pendingLabel;
  bool get _hasPending => _pendingSequence != null;
  String _savePathHint = 'Android/data/.../files/signify_capture/';

  int get _rawFrameSkipMod => _resIndex == 2 ? 2 : 1;
  bool get _alternateMediaPipe => true;
  int get _effectiveEmotionSkip =>
      _resIndex == 0 ? 5 : (_resIndex == 1 ? 6 : 8);

  bool get _isActivelySigning =>
      _signActive || _signBuffer.length >= kSignSkipEmotionBufferThreshold;

  @override
  void initState() {
    super.initState();
    _cameraIndex = widget.cameras.indexWhere(
      (c) => c.lensDirection == CameraLensDirection.front,
    );
    if (_cameraIndex < 0) _cameraIndex = 0;
    _currentCamera = widget.cameras[_cameraIndex];
    _loadModels();
    _initializeCamera();
    SharedPreferences.getInstance().then((p) async {
      final n = p.getString('member_name');
      if (n != null && n.isNotEmpty) {
        _memberController.text = n;
        _memberName = n;
      }
      await _scanExistingCaptureFiles();
    });
  }

  double _handSpan(List<dynamic> lm) {
    final double dx = lm[0].x - lm[9].x;
    final double dy = lm[0].y - lm[9].y;
    return math.sqrt(dx * dx + dy * dy);
  }

  Widget _maybeBoundary(Widget w) =>
      kRepaintBoundary ? RepaintBoundary(child: w) : w;

  Future<void> _loadModels() async {
    try {
      await _signService.load();
      _signUsesGpu = _signService.isGpu;
      if (_signService.labels.isNotEmpty &&
          !_signService.labels.contains(_recordLabel)) {
        _recordLabel = _signService.labels.length > 106
            ? _signService.labels[106]
            : _signService.labels[0];
      }
    } catch (e, st) {
      debugPrint('❌ Sign Model load error: $e\n$st');
    }

    try {
      await _emotionService.load();
      _emotionUsesGpu = _emotionService.isGpu;
    } catch (e, st) {
      debugPrint('❌ Emotion Model load error: $e\n$st');
    }

    if (mounted) setState(() => _modelsReady = true);
    debugPrint('✅ SIGN GPU: $_signUsesGpu | EMO GPU: $_emotionUsesGpu');
    debugPrint('✅ Model loading sequence finished');
  }

  Future<void> _initializeCamera() async {
    final status = await Permission.camera.request();
    if (status != PermissionStatus.granted) return;

    if (_controller != null) {
      try {
        await _controller!.dispose();
      } catch (_) {}
      _controller = null;
    }

    _sensorOrientation = '${_currentCamera.sensorOrientation}°';
    final resOption = kResolutionOptions[_resIndex];

    _controller = CameraController(
      _currentCamera,
      resOption.preset,
      enableAudio: false,
    );

    try {
      await _controller!.initialize();
    } catch (e) {
      debugPrint('Camera init failed: $e');
      return;
    }

    await _applyBackZoom();

    final pv = _controller!.value.previewSize;
    final previewStr = pv == null
        ? 'null'
        : '${pv.width.toInt()} × ${pv.height.toInt()}';

    _faceDetector ??= await FaceDetector.create();
    _handPlugin ??= HandLandmarkerPlugin.create(
      numHands: 2,
      minHandDetectionConfidence: kHandDetectionConfidence,
      delegate: HandLandmarkerDelegate.gpu,
    );

    _handSub ??= _handPlugin!.landmarkStream.listen((hands) {
      final lms = <Landmark>[];
      if (hands.isNotEmpty) {
        final h0 = hands[0].landmarks;
        for (final lm in h0) {
          lms.add(Landmark(lm.x, lm.y, lm.z));
        }

        bool addSecond = false;
        if (hands.length > 1) {
          final h1 = hands[1].landmarks;
          final double dx = h0[0].x - h1[0].x;
          final double dy = h0[0].y - h1[0].y;
          final double dist = math.sqrt(dx * dx + dy * dy);

          if (!kGhostFilter) {
            addSecond = dist > 0.12;
          } else {
            final double s0 = _handSpan(h0);
            final double s1 = _handSpan(h1);
            final double ratio = (s0 > 0 && s1 > 0) ? s1 / s0 : 0.0;
            final bool ok =
                dist > 0.12 &&
                s1 > kGhostMinSpan &&
                ratio > kGhostMinRatio &&
                ratio < kGhostMaxRatio;
            if (ok) {
              _secondOkStreak++;
              _secondMissStreak = 0;
            } else {
              _secondMissStreak++;
              _secondOkStreak = 0;
            }
            if (!_secondHandActive && _secondOkStreak >= kGhostConfirmFrames) {
              _secondHandActive = true;
            }
            if (_secondHandActive && _secondMissStreak >= kGhostConfirmFrames) {
              _secondHandActive = false;
            }
            addSecond = _secondHandActive && dist > 0.12;
          }
          if (!addSecond) _ghostRejectedCount++;
        } else if (kGhostFilter) {
          _secondMissStreak++;
          _secondOkStreak = 0;
          if (_secondMissStreak >= kGhostConfirmFrames) {
            _secondHandActive = false;
          }
        }

        if (addSecond) {
          for (final lm in hands[1].landmarks) {
            lms.add(Landmark(lm.x, lm.y, lm.z));
          }
        }
      } else {
        _secondOkStreak = 0;
        _secondMissStreak = 0;
        _secondHandActive = false;
      }
      _lastHandLandmarks = lms;

      if (lms.length >= 21) {
        final h0 = lms.sublist(0, 21);
        final span = _handSpan(h0);
        _lastHandSpan = span;
        final threshold = _isFrontCamera ? kMinHandSpanFront : kMinHandSpanBack;
        _handTooSmall = span < threshold;
      } else {
        _lastHandSpan = 0;
        _handTooSmall = false;
      }
    });

    if (mounted) {
      setState(() {
        _previewSize = previewStr;
        _isSwitching = false;
      });
    }
    _controller!.startImageStream(_processCameraImage);
  }

  Future<void> _applyBackZoom() async {
    final c = _controller;
    if (c == null || !c.value.isInitialized) return;
    try {
      final minZ = await c.getMinZoomLevel();
      final maxZ = await c.getMaxZoomLevel();
      final target = _isFrontCamera ? 1.0 : _backZoom;
      final z = target.clamp(minZ, maxZ).toDouble();
      await c.setZoomLevel(z);

      final nativeFov = _isFrontCamera ? kFrontFovDeg : kBackFovDeg;
      final effectiveFov = nativeFov / z;

      _zoomNow = z;
      _minZoom = minZ;
      _maxZoom = maxZ;
      _zoomInfo =
          '${z.toStringAsFixed(2)}x (${minZ.toStringAsFixed(1)}–${maxZ.toStringAsFixed(1)})';
      _fovNativeDeg = nativeFov;
      _fovEffectiveDeg = effectiveFov;

      debugPrint(
        '🔍 ZOOM ${_isFrontCamera ? "FRONT" : "BACK"}: $_zoomInfo '
        '| FOV ~${nativeFov.toStringAsFixed(0)}° → '
        '${effectiveFov.toStringAsFixed(0)}° eff '
        '| sensorOrientation=${c.description.sensorOrientation}',
      );
    } catch (e) {
      _zoomInfo = 'failed';
      _fovNativeDeg = _isFrontCamera ? kFrontFovDeg : kBackFovDeg;
      _fovEffectiveDeg = _fovNativeDeg;
      debugPrint('⚠️ ZOOM failed: $e');
    }
  }

  Future<void> _setBackZoom(double z) async {
    _backZoom = z;
    _resetSignStream();
    await _applyBackZoom();
    if (mounted) setState(() {});
  }

  void _toggleMirrorBack() {
    setState(() {
      _mirrorBack = !_mirrorBack;
      _resetSignStream();
    });
    debugPrint('🪞 MIRROR BACK = $_mirrorBack');
  }

  void _toggleEmotion() {
    setState(() {
      _emotionOn = !_emotionOn;
      _lastFaceLandmarks.clear();
      _emotionVoteBuffer.clear();
      _emotionFrameCounter = 0;
      _lastEmotion = '—';
      _lastEmotionConf = 0.0;
      _lastEmotionProbs = [0, 0, 0, 0];
      _lastEmoPredictMs = 0;
      _lastEmoTotalMs = 0;
      _emotionError = null;
      _lastCropMean = 0.0;
      _fps = 0;
      _framesSinceFps = 0;
      _lastFpsTime = DateTime.now().millisecondsSinceEpoch;
    });
    _resetSignStream();
    debugPrint('😊 EMOTION ${_emotionOn ? "ON" : "OFF"}');
  }

  Future<void> _cycleResolution() async {
    if (_isSwitching) return;
    setState(() {
      _isSwitching = true;
      _lastResult = null;
      _lastHandLandmarks = [];
      _lastFaceLandmarks = [];
      _resetSignStream();
      _emotionVoteBuffer.clear();
      _frameSkipCounter = 0;
      _processFrameCounter = 0;
      _resIndex = (_resIndex + 1) % kResolutionOptions.length;
    });
    try {
      await _controller?.stopImageStream();
    } catch (_) {}
    await _initializeCamera();
  }

  Future<void> _switchCamera() async {
    if (_isSwitching || widget.cameras.length < 2) return;
    if (_hasPending) return; // don't switch mid-confirm
    setState(() {
      _isSwitching = true;
      _lastResult = null;
      _lastHandLandmarks = [];
      _lastFaceLandmarks = [];
      _resetSignStream();
      _emotionVoteBuffer.clear();
      _emotionFrameCounter = 0;
      _lastEmotion = '—';
      _lastEmotionConf = 0.0;
      _lastEmotionProbs = [0, 0, 0, 0];
      _lastCropMean = 0.0;
      _lastLmMean = 0.0;
      _emotionError = null;
    });
    try {
      await _controller?.stopImageStream();
    } catch (_) {}
    _cameraIndex = (_cameraIndex + 1) % widget.cameras.length;
    _currentCamera = widget.cameras[_cameraIndex];
    await _initializeCamera();
  }

  Future<void> _processCameraImage(CameraImage image) async {
    if (_isDetecting) return;
    if (_isSwitching) return;

    _frameSkipCounter++;
    if (_frameSkipCounter % _rawFrameSkipMod != 0) return;

    _isDetecting = true;
    final stopwatch = Stopwatch()..start();
    _processFrameCounter++;

    try {
      final bool isHandFrame = !_emotionOn || (_processFrameCounter % 2 == 0);
      final bool isFaceFrame = _emotionOn && (_processFrameCounter % 2 == 1);

      if (isHandFrame) {
        try {
          _handPlugin?.processFrame(
            image,
            _controller!.description.sensorOrientation,
          );
        } catch (e) {
          debugPrint('Hand error: $e');
        }
      }

      if (isFaceFrame) {
        final faces = await _faceDetector?.detectFacesFromCameraImage(image);
        _lastFaceLandmarks.clear();
        if (faces != null && faces.isNotEmpty) {
          final mesh = faces.first.mesh;
          if (mesh != null) {
            final frameW = image.width.toDouble();
            final frameH = image.height.toDouble();
            for (final point in mesh.points) {
              final px = point.x ?? 0.0;
              final py = point.y ?? 0.0;
              final pz = point.z ?? 0.0;
              final nx = (px > 1.5) ? (px / frameW) : px;
              final ny = (py > 1.5) ? (py / frameH) : py;
              _lastFaceLandmarks.add(Landmark(nx, ny, pz));
            }
          }
        }
      }

      final inferenceTime = stopwatch.elapsedMilliseconds;
      _framesSinceFps++;
      final now = DateTime.now().millisecondsSinceEpoch;
      if (now - _lastFpsTime > 1000) {
        _fps = _framesSinceFps * 1000 / (now - _lastFpsTime);
        _framesSinceFps = 0;
        _lastFpsTime = now;
      }

      final shouldUpdateUI = (now - _lastUIUpdateMs) >= kUIThrottleMs;
      if (mounted && shouldUpdateUI) {
        _lastUIUpdateMs = now;
        setState(() {
          _lastResult = FrameResult(
            faceLandmarks: List.from(_lastFaceLandmarks),
            handLandmarks: List.from(_lastHandLandmarks),
            inferenceTimeMs: inferenceTime,
          );
          _frameSize = '${image.width} × ${image.height}';
          _frameCount++;
        });
      }

      if (_modelsReady && isHandFrame) {
        _updateSignStream();
      }

      if (_modelsReady &&
          _emotionOn &&
          isFaceFrame &&
          _lastFaceLandmarks.length >= 400 &&
          !_emotionInFlight &&
          !_isActivelySigning) {
        _emotionFrameCounter++;
        if (_emotionFrameCounter % _effectiveEmotionSkip == 0) {
          _emotionInFlight = true;
          _runEmotionInference(
            image,
            _lastFaceLandmarks,
          ).whenComplete(() => _emotionInFlight = false);
        }
      }
    } catch (e, st) {
      debugPrint('Detection error: $e\n$st');
    } finally {
      _isDetecting = false;
    }
  }

  List<List<double>>? _buildSequenceFromBuffer() {
    if (_signBuffer.length < kSignMinFramesToPredict) return null;

    final int tMin = _signBuffer.first.key;
    final int tMax = _signBuffer.last.key;
    if (tMax <= tMin) return null;

    bool slotEmpty(List<double> f, int h) {
      for (int k = h * 63; k < h * 63 + 63; k++) {
        if (f[k] != 0.0) return false;
      }
      return true;
    }

    final List<List<double>> sampled = [];
    int lo = 0;
    for (int i = 0; i < 30; i++) {
      final targetTs = tMin + ((tMax - tMin) * i / 29).round();
      while (lo < _signBuffer.length - 2 &&
          _signBuffer[lo + 1].key <= targetTs) {
        lo++;
      }
      final a = _signBuffer[lo];
      final b = _signBuffer[math.min(lo + 1, _signBuffer.length - 1)];
      final span = b.key - a.key;
      final double t = span <= 0
          ? 0.0
          : ((targetTs - a.key) / span).clamp(0.0, 1.0).toDouble();
      final out = List<double>.filled(kSignFeaturesPerFrame, 0.0);
      for (int h = 0; h < 2; h++) {
        final bool emptyA = slotEmpty(a.value, h);
        final bool emptyB = slotEmpty(b.value, h);
        if (emptyA || emptyB) {
          final src = t < 0.5 ? a.value : b.value;
          for (int k = h * 63; k < h * 63 + 63; k++) {
            out[k] = src[k];
          }
        } else {
          for (int k = h * 63; k < h * 63 + 63; k++) {
            out[k] = a.value[k] + (b.value[k] - a.value[k]) * t;
          }
        }
      }
      sampled.add(out);
    }

    final sequence = <List<double>>[];
    for (int i = 0; i < 30; i++) {
      final frame = List<double>.filled(252, 0.0);
      for (int j = 0; j < kSignFeaturesPerFrame; j++) {
        frame[j] = sampled[i][j];
      }
      if (i > 0) {
        for (int j = 0; j < kSignFeaturesPerFrame; j++) {
          frame[kSignFeaturesPerFrame + j] = sampled[i][j] - sampled[i - 1][j];
        }
      }
      sequence.add(frame);
    }
    return sequence;
  }

  void _runContinuousInference() {
    final sequence = _buildSequenceFromBuffer();
    if (sequence == null) return;

    final signSw = Stopwatch()..start();
    final result = _signService.predict(sequence);
    _lastSignMs = signSw.elapsedMilliseconds;
    if (result == null) return;

    final (label, conf, probs) = result;
    setState(() {
      _lastSignProbs = probs;
      _lastSign = label;
      _lastSignConf = conf;
    });

    if (conf < kSignMinConfidence) return;

    _signVoteBuffer.add(label);
    if (_signVoteBuffer.length > kSignVoteWindow) {
      _signVoteBuffer.removeAt(0);
    }
    if (_signVoteBuffer.length < kSignVoteWindow) return;

    final counts = <String, int>{};
    for (final l in _signVoteBuffer) {
      counts[l] = (counts[l] ?? 0) + 1;
    }
    final winner = counts.entries.reduce((a, b) => a.value >= b.value ? a : b);

    if (winner.value < kSignStableVoteCount) return;

    if (winner.key == kRestClassName) {
      if (winner.value >= 6) {
        debugPrint('🛑 REST BLOCKED (${winner.value}/$kSignVoteWindow)');
        setState(() {
          _restBlockedCount++;
          _signVoteBuffer.clear();
          _signCooldownUntil =
              DateTime.now().millisecondsSinceEpoch +
              (kSignCooldownSeconds * 1000).toInt();
        });
      } else {
        debugPrint(
          '🟡 REST weak (${winner.value}/$kSignVoteWindow) — ignoring',
        );
        setState(() {
          _restWeakCount++;
        });
      }
      return;
    }

    if (_sentenceBuffer.isEmpty || _sentenceBuffer.last != winner.key) {
      debugPrint(
        'SIGN: committed ${_displayLabel(winner.key)} (${winner.value}/$kSignVoteWindow)',
      );
      setState(() {
        _sentenceBuffer.add(winner.key);
        _signVoteBuffer.clear();
        _signCooldownUntil =
            DateTime.now().millisecondsSinceEpoch +
            (kSignCooldownSeconds * 1000).toInt();
      });
    }
  }

  void _updateSignStream() {
    if (_hasPending) return;

    final nowMs = DateTime.now().millisecondsSinceEpoch;
    final bufferLimitMs = (kSignBufferSeconds * 1000).toInt();
    _signBuffer.removeWhere((e) => nowMs - e.key > bufferLimitMs);

    if (_lastHandLandmarks.isEmpty) {
      _signNoHandFrames++;
      if (_signNoHandFrames >= kSignHandDropDelay) {
        if (_recordAutoArm) {
          final seq = _buildSequenceFromBuffer();
          if (seq != null) {
            if (_confirmBeforeSave) {
              setState(() {
                _pendingSequence = seq;
                _pendingLabel = _recordLabel;
              });
              _bufferState = 'pending confirm';
              return;
            } else {
              _saveClip(_recordLabel, seq, 'auto_hand_drop');
            }
          }
        }
        _signActive = false;
        _signBuffer.clear();
        _signMotionHistory.clear();
        _lastSignPositions = null;
        _signPredictCounter = 0;
        _bufferState = 'idle (no hand)';
      }
      return;
    }
    _signNoHandFrames = 0;

    if (_lastHandLandmarks.length >= 21) {
      final h0 = _lastHandLandmarks.sublist(0, 21);
      _spanNow = _handSpan(h0);
      if (kLogHandSpan && _processFrameCounter % 15 == 0) {
        final zoomStr = _isFrontCamera
            ? 'FRONT'
            : 'BACK ${_backZoom.toStringAsFixed(1)}x mirror=$_mirrorBack';
        final fovStr = _fovEffectiveDeg > 0
            ? ' fov=${_fovEffectiveDeg.toStringAsFixed(0)}°'
            : '';
        debugPrint(
          '📏 SPAN $zoomStr$fovStr: '
          '${_spanNow.toStringAsFixed(3)}  '
          'wrist=(${h0[0].x.toStringAsFixed(2)},${h0[0].y.toStringAsFixed(2)})',
        );
      }
    }

    final frame = List<double>.filled(kSignFeaturesPerFrame, 0.0);
    final handCount = _lastHandLandmarks.length ~/ 21;
    for (int h = 0; h < math.min(handCount, 2); h++) {
      for (int i = 0; i < 21; i++) {
        final lm = _lastHandLandmarks[h * 21 + i];
        final base = h * 63 + i * 3;
        double lx, ly;
        if (_isFrontCamera) {
          lx = 1.0 - lm.y;
          ly = 1.0 - lm.x;
        } else if (_mirrorBack) {
          lx = lm.y;
          ly = lm.x;
        } else {
          lx = 1.0 - lm.y;
          ly = lm.x;
        }
        frame[base + 0] = lx;
        frame[base + 1] = ly;
        frame[base + 2] = lm.z;
      }
    }

    double motion = 0.0;
    if (_lastSignPositions != null) {
      double sumSq = 0.0;
      for (int i = 0; i < kSignFeaturesPerFrame; i++) {
        final d = frame[i] - _lastSignPositions![i];
        sumSq += d * d;
      }
      motion = math.sqrt(sumSq);
    }
    _lastMotion = motion;
    _lastSignPositions = frame;

    _signMotionHistory.add(motion);
    if (_signMotionHistory.length > kSignMotionHistoryLen) {
      _signMotionHistory.removeAt(0);
    }

    final anyMotion = _signMotionHistory.any(
      (m) => m > kSignMotionStartThreshold,
    );
    if (!anyMotion) {
      if (_recordAutoArm) {
        final seq = _buildSequenceFromBuffer();
        if (seq != null) {
          if (_confirmBeforeSave) {
            setState(() {
              _pendingSequence = seq;
              _pendingLabel = _recordLabel;
            });
            _bufferState = 'pending confirm';
            return;
          } else {
            _saveClip(_recordLabel, seq, 'auto_still');
          }
        }
      }
      _signActive = false;
      _signBuffer.clear();
      _bufferState = 'idle (still)';
      return;
    }

    _signActive = true;
    _signBuffer.add(MapEntry(nowMs, frame));

    if (_signBuffer.length >= 2) {
      _signBufSpan = (_signBuffer.last.key - _signBuffer.first.key) / 1000.0;
    } else {
      _signBufSpan = 0.0;
    }

    if (nowMs < _signCooldownUntil) {
      _bufferState = 'cooldown';
      return;
    }

    _signPredictCounter++;
    if (_signPredictCounter % kSignPredictEveryNFrames != 0) {
      _bufferState = 'active buf=${_signBuffer.length}';
      return;
    }

    _bufferState = 'active (predict)';
    _runContinuousInference();
  }

  void _resetSignStream() {
    _signBuffer.clear();
    _lastSignPositions = null;
    _signMotionHistory.clear();
    _signNoHandFrames = 0;
    _signPredictCounter = 0;
    _signCooldownUntil = 0;
    _signActive = false;
    _signVoteBuffer.clear();
    _bufferState = 'idle';
    _lastSignProbs = [];
    _lastSignConf = 0.0;
    _lastSign = '—';
  }

  // ════════════════════════════════════════════════════════════════════
  // 🆕 DATA COLLECTION HELPERS
  // ════════════════════════════════════════════════════════════════════
  String _encodeSequenceBase64(List<List<double>> sequence) {
    final flat = <double>[];
    for (final row in sequence) {
      flat.addAll(row);
    }
    return base64Encode(Float32List.fromList(flat).buffer.asUint8List());
  }

  void _cycleRecordLabel(int dir) {
    final labels = _signService.labels;
    if (labels.isEmpty) return;
    int idx = labels.indexOf(_recordLabel);
    if (idx < 0) idx = labels.length > 106 ? 106 : 0;
    final newIdx = (idx + dir + labels.length) % labels.length;
    setState(() => _recordLabel = labels[newIdx]);
  }

  void _jumpToLabel(int index) {
    final labels = _signService.labels;
    if (labels.isEmpty) return;
    final clamped = index.clamp(0, labels.length - 1);
    setState(() => _recordLabel = labels[clamped]);
  }

  void _manualSaveClip() {
    final seq = _buildSequenceFromBuffer();
    if (seq == null) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('❌ Buffer too short — do the sign first'),
            duration: Duration(milliseconds: 1200),
          ),
        );
      }
      return;
    }
    if (_confirmBeforeSave) {
      setState(() {
        _pendingSequence = seq;
        _pendingLabel = _recordLabel;
      });
    } else {
      _saveClip(_recordLabel, seq, 'manual');
    }
  }

  void _enqueueWrite(Future<void> Function() fn) {
    _writeChain = _writeChain.then<void>((_) async {
      try {
        await fn();
      } catch (e) {
        debugPrint('❌ capture write error: $e');
      }
    });
  }

  Future<Directory> _captureDir() async {
    final baseDir =
        await getExternalStorageDirectory() ??
        await getApplicationDocumentsDirectory();
    final capDir = Directory('${baseDir.path}/signify_capture');
    if (!await capDir.exists()) await capDir.create(recursive: true);
    return capDir;
  }

  Future<File> _getCaptureFile() async {
    final cam = _isFrontCamera ? 'front' : 'back';
    final existing = _captureFiles[cam];
    if (existing != null && await existing.exists()) return existing;
    final capDir = await _captureDir();
    final safe = _memberName.replaceAll(RegExp(r'[^a-zA-Z0-9_-]'), '_');
    final f = File('${capDir.path}/${safe}_${cam}.txt');
    _captureFiles[cam] = f;
    return f;
  }

  Future<void> _scanExistingCaptureFiles() async {
    final memberSnapshot = _memberName;
    final safe = memberSnapshot.replaceAll(RegExp(r'[^a-zA-Z0-9_-]'), '_');
    final capDir = await _captureDir();
    int total = 0;
    final counts = <String, int>{};
    await for (final f in capDir.list()) {
      if (f is File && f.path.endsWith('.txt')) {
        final name = f.path.split('/').last;
        if (!name.startsWith('${safe}_')) continue;
        try {
          final text = await f.readAsString();
          final matches = RegExp(
            r'^label=(.+)$',
            multiLine: true,
          ).allMatches(text);
          for (final m in matches) {
            final label = m.group(1)?.trim();
            if (label != null) {
              counts[label] = (counts[label] ?? 0) + 1;
              total++;
            }
          }
        } catch (_) {}
      }
    }
    if (mounted && _memberName == memberSnapshot) {
      setState(() {
        _recordCounts
          ..clear()
          ..addAll(counts);
        _recordClipCounter = total;
        final idx = capDir.path.indexOf('Android/');
        _savePathHint = idx >= 0
            ? capDir.path.substring(idx)
            : 'signify_capture/';
      });
      debugPrint('📂 Restored counters: $total clips, ${counts.length} labels');
    }
  }

  void _saveClip(String label, List<List<double>> sequence, String trigger) {
    _recordClipCounter++;
    _recordCounts[label] = (_recordCounts[label] ?? 0) + 1;

    final cam = _isFrontCamera ? 'front' : 'back';
    final b64 = _encodeSequenceBase64(sequence);
    final clipId = DateTime.now().microsecondsSinceEpoch;

    final buf = StringBuffer();
    buf.writeln('===CLIP_START===');
    buf.writeln('label=$label');
    buf.writeln('member=$_memberName');
    buf.writeln('cam=$cam');
    buf.writeln('clip_id=$clipId');
    buf.writeln('zoom=${_zoomNow.toStringAsFixed(2)}');
    buf.writeln('frames=${sequence.length}');
    buf.writeln('features=${sequence[0].length}');
    buf.writeln('clip_index=$_recordClipCounter');
    buf.writeln('trigger=$trigger');
    buf.writeln('timestamp=${DateTime.now().toIso8601String()}');
    buf.writeln('data_b64:');
    const chunk = 900;
    for (int i = 0; i < b64.length; i += chunk) {
      final end = (i + chunk < b64.length) ? i + chunk : b64.length;
      buf.writeln(b64.substring(i, end));
    }
    buf.writeln('===CLIP_END===');
    final payload = buf.toString();

    _enqueueWrite(() async {
      final f = await _getCaptureFile();
      await f.writeAsString(payload, mode: FileMode.append, flush: true);
      debugPrint('💾 clip #$_recordClipCounter → ${f.path}');
    });

    if (mounted) {
      setState(() {});
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            '💾 #$_recordClipCounter  $label  (${_recordCounts[label]} total)',
          ),
          duration: const Duration(milliseconds: 900),
        ),
      );
    }
  }

  Future<void> _undoLastClip() async {
    final f = await _getCaptureFile();
    if (!await f.exists()) return;
    final text = await f.readAsString();
    final startIdx = text.lastIndexOf('===CLIP_START===');
    final endIdx = text.lastIndexOf('===CLIP_END===');
    if (startIdx < 0 || endIdx < 0) return;
    final block = text.substring(startIdx, endIdx + '===CLIP_END==='.length);
    final label = RegExp(
      r'^label=(.+)$',
      multiLine: true,
    ).firstMatch(block)?.group(1);
    await f.writeAsString(text.substring(0, startIdx), flush: true);
    if (label != null) {
      _recordCounts[label] = math.max(0, (_recordCounts[label] ?? 0) - 1);
    }
    _recordClipCounter = math.max(0, _recordClipCounter - 1);
    if (mounted) {
      setState(() {});
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('↩️ Undid last clip'),
          duration: Duration(milliseconds: 800),
        ),
      );
    }
  }

  Future<void> _shareCaptureFile() async {
    final files = <XFile>[];
    final capDir = await _captureDir();
    await for (final f in capDir.list()) {
      if (f is File && f.path.endsWith('.txt')) {
        files.add(XFile(f.path));
      }
    }
    if (files.isEmpty) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(const SnackBar(content: Text('No capture files yet')));
      }
      return;
    }
    await Share.shareXFiles(files, text: 'Signify capture — $_memberName');
  }

  void _acceptPending() {
    final seq = _pendingSequence;
    final label = _pendingLabel;
    if (seq == null || label == null) return;
    _saveClip(label, seq, 'confirm');
    setState(() {
      _pendingSequence = null;
      _pendingLabel = null;
    });
    _resetSignStream();
  }

  void _redoPending() {
    setState(() {
      _pendingSequence = null;
      _pendingLabel = null;
    });
    _resetSignStream();
  }

  void _skipPending() {
    setState(() {
      _pendingSequence = null;
      _pendingLabel = null;
    });
    _resetSignStream();
  }

  Future<void> _runEmotionInference(
    CameraImage image,
    List<Landmark> faceLandmarks,
  ) async {
    String? localError;
    final emoTotalSw = Stopwatch()..start();
    try {
      final double aspect = image.width / image.height;

      final preview = <Landmark>[];
      for (final lm in faceLandmarks) {
        if (_isFrontCamera) {
          preview.add(Landmark(lm.y, (1.0 - lm.x) * aspect, lm.z));
        } else {
          preview.add(Landmark(1.0 - lm.y, lm.x * aspect, lm.z));
        }
      }

      double xMin = preview.map((l) => l.x).reduce(math.min);
      double xMax = preview.map((l) => l.x).reduce(math.max);
      double yMin = preview.map((l) => l.y).reduce(math.min);
      double yMax = preview.map((l) => l.y).reduce(math.max);

      final double cx = (xMin + xMax) / 2;
      final double cy = (yMin + yMax) / 2;
      final double size = math.max(xMax - xMin, yMax - yMin) * 1.55;

      final double x0 = (cx - size * 0.50).clamp(0.0, 1.0);
      final double x1 = (cx + size * 0.50).clamp(0.0, 1.0);
      final double y0 = (cy - size * 0.65).clamp(0.0, aspect) / aspect;
      final double y1 = (cy + size * 0.35).clamp(0.0, aspect) / aspect;

      final yPlane = image.planes[0];
      final cropArgs = <String, dynamic>{
        'bytes': yPlane.bytes,
        'width': image.width,
        'height': image.height,
        'rowStride': yPlane.bytesPerRow,
        'pixelStride': yPlane.bytesPerPixel ?? 1,
        'x0': x0,
        'x1': x1,
        'y0': y0,
        'y1': y1,
        'isFrontCamera': _isFrontCamera,
      };
      final List<double> raw = kInlineFaceCrop
          ? _extractFaceCropInBackground(cropArgs)
          : await compute(_extractFaceCropInBackground, cropArgs);

      double rawMean = 0.0;
      for (double v in raw) {
        rawMean += v;
      }
      rawMean /= raw.length;

      final crop = List<double>.filled(48 * 48, 0.0);
      for (int y = 0; y < 48; y++) {
        for (int x = 0; x < 48; x++) {
          int srcIdx;
          switch (_cropRotation) {
            case 90:
              srcIdx = x * 48 + (47 - y);
              break;
            case 180:
              srcIdx = (47 - y) * 48 + (47 - x);
              break;
            case 270:
              srcIdx = (47 - x) * 48 + y;
              break;
            default:
              srcIdx = y * 48 + x;
          }
          crop[y * 48 + x] = raw[srcIdx];
        }
      }

      final lmVec = <double>[];
      for (final lm in preview) {
        lmVec.add(lm.x);
        lmVec.add(lm.y);
      }
      double lmMin = lmVec.reduce(math.min);
      double lmMax = lmVec.reduce(math.max);
      double lmSum = 0.0;
      for (final v in lmVec) {
        lmSum += v;
      }
      final lmMean = lmSum / lmVec.length;

      final engineered = engineeredFeatures(lmVec);

      final emoPredSw = Stopwatch()..start();
      final result = _emotionService.predict(crop, lmVec, engineered);
      final emoPredMs = emoPredSw.elapsedMilliseconds;
      if (result == null) {
        localError = 'predict → null';
      } else {
        final (_, _, rawProbs) = result;
        final weighted = rawProbs;

        int frameIdx = 0;
        double frameTop = weighted[0];
        for (int i = 1; i < 4; i++) {
          if (weighted[i] > frameTop) {
            frameTop = weighted[i];
            frameIdx = i;
          }
        }
        final frameLabel = EmotionModelService.classNames[frameIdx];

        if (frameTop >= kEmotionMinConfidence) {
          _emotionVoteBuffer.add(frameLabel);
          if (_emotionVoteBuffer.length > kEmotionSmoothingLen) {
            _emotionVoteBuffer.removeAt(0);
          }
        }

        String smoothedLabel = frameLabel;
        double smoothedConf = frameTop;
        if (_emotionVoteBuffer.isNotEmpty) {
          final counts = <String, int>{};
          for (final lbl in _emotionVoteBuffer) {
            counts[lbl] = (counts[lbl] ?? 0) + 1;
          }
          final winner = counts.entries.reduce(
            (a, b) => a.value >= b.value ? a : b,
          );
          smoothedLabel = winner.key;
          final smoothedIdx = EmotionModelService.classNames.indexOf(
            smoothedLabel,
          );
          if (smoothedIdx >= 0) smoothedConf = weighted[smoothedIdx];
        }

        if (!mounted || !_emotionOn) return;
        setState(() {
          _lastEmoPredictMs = emoPredMs;
          _lastEmoTotalMs = emoTotalSw.elapsedMilliseconds;
          _lastEmotionProbs = weighted;
          _lastCropMean = rawMean;
          _lastLmMean = lmMean;
          _emotionError = null;
          _lastEmotion = smoothedLabel;
          _lastEmotionConf = smoothedConf;
        });
      }
    } catch (e, st) {
      localError = e.toString();
    }

    if (localError != null && mounted) {
      setState(() {
        _emotionError = localError;
      });
    }
  }

  @override
  void dispose() {
    _handSub?.cancel();
    _controller?.dispose();
    _faceDetector?.dispose();
    _handPlugin?.dispose();
    _signService.dispose();
    _emotionService.dispose();
    _memberController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final ctrl = _controller;
    if (ctrl == null || !ctrl.value.isInitialized) {
      return const Scaffold(body: Center(child: CircularProgressIndicator()));
    }

    return Scaffold(
      appBar: AppBar(
        title: const Text(
          'Plugin Test — v6sb (142 classes) + v12.4 emo',
          style: TextStyle(fontSize: 16),
        ),
        actions: [
          IconButton(
            icon: const Icon(Icons.cameraswitch),
            tooltip: 'Flip camera',
            onPressed: _isSwitching ? null : _switchCamera,
          ),
          IconButton(
            icon: Icon(_showOverlay ? Icons.visibility : Icons.visibility_off),
            tooltip: 'Toggle landmarks',
            onPressed: () => setState(() => _showOverlay = !_showOverlay),
          ),
          IconButton(
            icon: const Icon(Icons.delete_sweep),
            tooltip: 'Clear sentence',
            onPressed: () => setState(() {
              _sentenceBuffer.clear();
              _resetSignStream();
              _emotionVoteBuffer.clear();
              _restBlockedCount = 0;
              _restWeakCount = 0;
            }),
          ),
        ],
      ),
      body: Stack(
        children: [
          Positioned.fill(
            child: ClipRect(
              child: FittedBox(
                fit: BoxFit.cover,
                clipBehavior: Clip.hardEdge,
                child: SizedBox(
                  width: ctrl.value.previewSize!.height,
                  height: ctrl.value.previewSize!.width,
                  child: CameraPreview(ctrl),
                ),
              ),
            ),
          ),
          if (_showOverlay && _lastResult != null)
            Positioned.fill(
              child: IgnorePointer(
                child: _maybeBoundary(
                  CustomPaint(
                    painter: LandmarkPainter(
                      faceLandmarks: _lastResult!.faceLandmarks,
                      handLandmarks: _lastResult!.handLandmarks,
                      previewSize: ctrl.value.previewSize!,
                      mirror: _isFrontCamera,
                      isFrontCamera: _isFrontCamera,
                      sensorOrientation: _currentCamera.sensorOrientation,
                      showFullHand: _showFullHandPts,
                      faceIsGreen: _emotionUsesGpu,
                    ),
                  ),
                ),
              ),
            ),
          Positioned(top: 20, left: 20, child: _buildStats()),
          if (_modelsReady)
            Positioned(top: 20, right: 20, child: _buildDebugStrip()),
          if (_modelsReady)
            Positioned(
              bottom: 20,
              left: 20,
              right: 20,
              child: _buildSignPanel(),
            ),
          if (_handTooSmall && _lastHandSpan > 0)
            Positioned(
              bottom: 220,
              left: 0,
              right: 0,
              child: Center(
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 16,
                    vertical: 8,
                  ),
                  decoration: BoxDecoration(
                    color: Colors.orange.withOpacity(0.85),
                    borderRadius: BorderRadius.circular(20),
                  ),
                  child: const Text(
                    '✋ Move closer to camera',
                    style: TextStyle(
                      color: Colors.white,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ),
              ),
            ),
          if (_isSwitching)
            const Positioned.fill(
              child: ColoredBox(
                color: Colors.black54,
                child: Center(child: CircularProgressIndicator()),
              ),
            ),
          if (!_modelsReady)
            const Positioned(
              top: 20,
              left: 0,
              right: 0,
              child: Center(
                child: Text(
                  'Loading models…',
                  style: TextStyle(color: Colors.white),
                ),
              ),
            ),
          if (_hasPending) _buildConfirmOverlay(),
        ],
      ),
    );
  }

  Widget _buildConfirmOverlay() {
    final matched = _lastSign == (_pendingLabel ?? '');
    return Positioned.fill(
      child: Container(
        color: Colors.black54,
        child: Center(
          child: Container(
            margin: const EdgeInsets.symmetric(horizontal: 20, vertical: 30),
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: Colors.black.withOpacity(0.94),
              borderRadius: BorderRadius.circular(16),
              border: Border.all(color: Colors.cyanAccent, width: 2),
            ),
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 360),
              child: SingleChildScrollView(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    const Text(
                      'CONFIRM CLIP',
                      style: TextStyle(
                        color: Colors.cyanAccent,
                        fontSize: 12,
                        fontWeight: FontWeight.bold,
                        letterSpacing: 1.5,
                      ),
                    ),
                    const SizedBox(height: 10),
                    FittedBox(
                      fit: BoxFit.scaleDown,
                      child: Text(
                        _displayLabel(_pendingLabel ?? '—'),
                        style: const TextStyle(
                          color: Colors.yellowAccent,
                          fontSize: 22,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                    ),
                    const SizedBox(height: 6),
                    Text(
                      'model: ${_displayLabel(_lastSign)} '
                      '(${(_lastSignConf * 100).toStringAsFixed(0)}%)',
                      style: TextStyle(
                        color: matched
                            ? Colors.greenAccent
                            : Colors.orangeAccent,
                        fontSize: 10,
                        fontWeight: FontWeight.w600,
                      ),
                      textAlign: TextAlign.center,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                    ),
                    const SizedBox(height: 4),
                    Text(
                      '${_pendingSequence!.length} frames · '
                      '${_pendingSequence![0].length} feats',
                      style: const TextStyle(
                        color: Colors.white54,
                        fontSize: 9,
                      ),
                    ),
                    const SizedBox(height: 14),
                    Row(
                      children: [
                        Expanded(
                          child: _confirmBtn(
                            '✓ ACCEPT',
                            Colors.green,
                            _acceptPending,
                          ),
                        ),
                        const SizedBox(width: 6),
                        Expanded(
                          child: _confirmBtn(
                            '↻ REDO',
                            Colors.orange,
                            _redoPending,
                          ),
                        ),
                        const SizedBox(width: 6),
                        Expanded(
                          child: _confirmBtn(
                            '✕ SKIP',
                            Colors.grey,
                            _skipPending,
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _confirmBtn(String text, Color color, VoidCallback onTap) {
    return GestureDetector(
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 10),
        decoration: BoxDecoration(
          color: color,
          borderRadius: BorderRadius.circular(10),
        ),
        child: FittedBox(
          fit: BoxFit.scaleDown,
          child: Text(
            text,
            style: const TextStyle(
              color: Colors.white,
              fontSize: 12,
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildDebugStrip() {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.end,
      mainAxisSize: MainAxisSize.min,
      children: [
        GestureDetector(
          onTap: () => setState(() => _debugExpanded = !_debugExpanded),
          child: Container(
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
            decoration: BoxDecoration(
              color: Colors.black.withOpacity(0.75),
              borderRadius: BorderRadius.circular(20),
              border: Border.all(color: Colors.orangeAccent, width: 1.2),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(
                  _debugExpanded ? Icons.expand_less : Icons.expand_more,
                  size: 14,
                  color: Colors.orangeAccent,
                ),
                const SizedBox(width: 4),
                const Text(
                  'DEBUG',
                  style: TextStyle(
                    color: Colors.orangeAccent,
                    fontSize: 9,
                    fontWeight: FontWeight.bold,
                    letterSpacing: 1.0,
                  ),
                ),
              ],
            ),
          ),
        ),
        if (_debugExpanded) ...[
          const SizedBox(height: 6),
          Container(
            width: 205,
            padding: const EdgeInsets.all(8),
            decoration: BoxDecoration(
              color: Colors.black.withOpacity(0.85),
              borderRadius: BorderRadius.circular(10),
              border: Border.all(color: Colors.orangeAccent, width: 1.5),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: [
                // 🆕 DATA COLLECTION
                const Text(
                  'DATA COLLECTION',
                  style: TextStyle(
                    color: Colors.amber,
                    fontSize: 9,
                    fontWeight: FontWeight.bold,
                    letterSpacing: 1.2,
                  ),
                ),
                const SizedBox(height: 4),
                TextField(
                  controller: _memberController,
                  style: const TextStyle(color: Colors.white, fontSize: 9),
                  decoration: const InputDecoration(
                    isDense: true,
                    contentPadding: EdgeInsets.symmetric(
                      horizontal: 4,
                      vertical: 3,
                    ),
                    hintText: 'member name',
                    hintStyle: TextStyle(color: Colors.white38, fontSize: 9),
                    border: OutlineInputBorder(),
                  ),
                  onChanged: (v) {
                    final newName = v.trim().isEmpty ? 'unknown' : v.trim();
                    if (newName == _memberName) return;
                    _memberName = newName;
                    _captureFiles.clear();
                    _pendingSequence = null;
                    _pendingLabel = null;
                    SharedPreferences.getInstance().then(
                      (p) => p.setString('member_name', _memberName),
                    );
                    _scanExistingCaptureFiles();
                  },
                ),
                const SizedBox(height: 4),
                Row(
                  children: [
                    GestureDetector(
                      onTap: () => _cycleRecordLabel(-1),
                      child: Container(
                        padding: const EdgeInsets.all(4),
                        color: Colors.white24,
                        child: const Icon(
                          Icons.chevron_left,
                          size: 14,
                          color: Colors.white,
                        ),
                      ),
                    ),
                    Expanded(
                      child: Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 4,
                          vertical: 4,
                        ),
                        color: Colors.white12,
                        child: Text(
                          _recordLabel,
                          style: const TextStyle(
                            color: Colors.yellowAccent,
                            fontSize: 8,
                            fontWeight: FontWeight.bold,
                          ),
                          overflow: TextOverflow.ellipsis,
                          textAlign: TextAlign.center,
                          maxLines: 1,
                        ),
                      ),
                    ),
                    GestureDetector(
                      onTap: () => _cycleRecordLabel(1),
                      child: Container(
                        padding: const EdgeInsets.all(4),
                        color: Colors.white24,
                        child: const Icon(
                          Icons.chevron_right,
                          size: 14,
                          color: Colors.white,
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 3),
                Row(
                  children: [
                    Expanded(
                      child: _jumpChip(
                        'FSL',
                        Colors.blueGrey,
                        () => _jumpToLabel(0),
                      ),
                    ),
                    const SizedBox(width: 3),
                    Expanded(
                      child: _jumpChip(
                        'REST',
                        Colors.redAccent,
                        () => _jumpToLabel(105),
                      ),
                    ),
                    const SizedBox(width: 3),
                    Expanded(
                      child: _jumpChip(
                        'CUST',
                        Colors.teal,
                        () => _jumpToLabel(106),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 4),
                GestureDetector(
                  onTap: () => setState(() {
                    _recordAutoArm = !_recordAutoArm;
                    if (_recordAutoArm) {
                      _emotionWasOnBeforeArm = _emotionOn;
                      if (_emotionOn) _toggleEmotion();
                    } else {
                      if (_emotionWasOnBeforeArm && !_emotionOn) {
                        _toggleEmotion();
                      }
                    }
                  }),
                  child: Container(
                    width: double.infinity,
                    padding: const EdgeInsets.symmetric(vertical: 5),
                    decoration: BoxDecoration(
                      color: _recordAutoArm ? Colors.redAccent : Colors.white24,
                      borderRadius: BorderRadius.circular(4),
                    ),
                    child: Text(
                      _recordAutoArm
                          ? '● ARMED (tap to disarm)'
                          : 'ARM AUTO-SAVE',
                      style: TextStyle(
                        color: _recordAutoArm ? Colors.white : Colors.white70,
                        fontSize: 8,
                        fontWeight: FontWeight.bold,
                      ),
                      textAlign: TextAlign.center,
                    ),
                  ),
                ),
                const SizedBox(height: 3),
                GestureDetector(
                  onTap: () =>
                      setState(() => _confirmBeforeSave = !_confirmBeforeSave),
                  child: Container(
                    width: double.infinity,
                    padding: const EdgeInsets.symmetric(vertical: 5),
                    decoration: BoxDecoration(
                      color: _confirmBeforeSave
                          ? Colors.purple
                          : Colors.white24,
                      borderRadius: BorderRadius.circular(4),
                    ),
                    child: Text(
                      _confirmBeforeSave ? '✓ CONFIRM: ON' : 'CONFIRM: OFF',
                      style: const TextStyle(
                        color: Colors.white,
                        fontSize: 8,
                        fontWeight: FontWeight.bold,
                      ),
                      textAlign: TextAlign.center,
                    ),
                  ),
                ),
                const SizedBox(height: 3),
                GestureDetector(
                  onTap: _manualSaveClip,
                  child: Container(
                    width: double.infinity,
                    padding: const EdgeInsets.symmetric(vertical: 5),
                    decoration: BoxDecoration(
                      color: Colors.green,
                      borderRadius: BorderRadius.circular(4),
                    ),
                    child: const Text(
                      'SAVE NOW',
                      style: TextStyle(
                        color: Colors.white,
                        fontSize: 8,
                        fontWeight: FontWeight.bold,
                      ),
                      textAlign: TextAlign.center,
                    ),
                  ),
                ),
                const SizedBox(height: 3),
                Row(
                  children: [
                    Expanded(
                      child: GestureDetector(
                        onTap: _undoLastClip,
                        child: Container(
                          padding: const EdgeInsets.symmetric(vertical: 5),
                          decoration: BoxDecoration(
                            color: Colors.orange.withOpacity(0.85),
                            borderRadius: BorderRadius.circular(4),
                          ),
                          child: const Text(
                            'UNDO',
                            style: TextStyle(
                              color: Colors.white,
                              fontSize: 8,
                              fontWeight: FontWeight.bold,
                            ),
                            textAlign: TextAlign.center,
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(width: 4),
                    Expanded(
                      child: GestureDetector(
                        onTap: _shareCaptureFile,
                        child: Container(
                          padding: const EdgeInsets.symmetric(vertical: 5),
                          decoration: BoxDecoration(
                            color: Colors.blueAccent,
                            borderRadius: BorderRadius.circular(4),
                          ),
                          child: const Text(
                            'SHARE',
                            style: TextStyle(
                              color: Colors.white,
                              fontSize: 8,
                              fontWeight: FontWeight.bold,
                            ),
                            textAlign: TextAlign.center,
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 3),
                Text(
                  _savePathHint,
                  style: const TextStyle(color: Colors.white38, fontSize: 7),
                  textAlign: TextAlign.center,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                ),
                const SizedBox(height: 3),
                Text(
                  'this label: ${_recordCounts[_recordLabel] ?? 0}  ·  total: $_recordClipCounter',
                  style: const TextStyle(color: Colors.white70, fontSize: 8),
                ),
                const Divider(color: Colors.white24, height: 8),
                const Text(
                  'PERF PROFILE',
                  style: TextStyle(
                    color: Colors.orangeAccent,
                    fontSize: 9,
                    fontWeight: FontWeight.bold,
                    letterSpacing: 1.2,
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  'ALT | skip=$_rawFrameSkipMod | emo=1/$_effectiveEmotionSkip',
                  style: const TextStyle(color: Colors.white70, fontSize: 9),
                ),
                const SizedBox(height: 4),
                Row(
                  children: [
                    Text(
                      'SIGN: ${_signUsesGpu ? "GPU" : "CPU"}',
                      style: TextStyle(
                        color: _signUsesGpu
                            ? Colors.greenAccent
                            : Colors.orangeAccent,
                        fontSize: 9,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const Text(
                      '  ·  ',
                      style: TextStyle(color: Colors.white38, fontSize: 9),
                    ),
                    Text(
                      'EMO: ${_emotionUsesGpu ? "GPU" : "CPU"}',
                      style: TextStyle(
                        color: _emotionUsesGpu
                            ? Colors.greenAccent
                            : Colors.orangeAccent,
                        fontSize: 9,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 4),
                Text(
                  'Hands: ${_showFullHandPts ? "21 pts (full)" : "6 pts (min)"} (≥${kFullHandMinFps.toStringAsFixed(0)} FPS = 21)',
                  style: const TextStyle(color: Colors.white54, fontSize: 8),
                ),
                const Divider(color: Colors.white24, height: 8),
                const Text(
                  'ROTATION',
                  style: TextStyle(
                    color: Colors.orangeAccent,
                    fontSize: 9,
                    fontWeight: FontWeight.bold,
                    letterSpacing: 1.2,
                  ),
                ),
                const SizedBox(height: 4),
                GestureDetector(
                  onTap: () => setState(() {
                    _cropRotation = (_cropRotation + 90) % 360;
                  }),
                  child: Container(
                    width: double.infinity,
                    padding: const EdgeInsets.symmetric(vertical: 6),
                    decoration: BoxDecoration(
                      color: Colors.white.withOpacity(0.12),
                      borderRadius: BorderRadius.circular(6),
                    ),
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.center,
                      children: [
                        const Icon(
                          Icons.rotate_right,
                          size: 14,
                          color: Colors.yellowAccent,
                        ),
                        const SizedBox(width: 6),
                        Text(
                          'Crop: ${_cropRotation}°',
                          style: const TextStyle(
                            color: Colors.yellowAccent,
                            fontSize: 11,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 4),
                const Divider(color: Colors.white24, height: 1),
                const SizedBox(height: 4),
                const Text(
                  'EMOTION (v12.4 · 3-input)',
                  style: TextStyle(
                    color: Colors.pinkAccent,
                    fontSize: 9,
                    fontWeight: FontWeight.bold,
                    letterSpacing: 1.2,
                  ),
                ),
                const SizedBox(height: 3),
                _tinyProb('Pos', _lastEmotionProbs[0]),
                _tinyProb('Neg', _lastEmotionProbs[1]),
                _tinyProb('Sur', _lastEmotionProbs[2]),
                _tinyProb('Neu', _lastEmotionProbs[3]),
                const SizedBox(height: 3),
                Text(
                  !_emotionOn
                      ? '→ OFF (model not running)'
                      : _emotionError == null
                      ? '→ $_lastEmotion (${(_lastEmotionConf * 100).toStringAsFixed(0)}%)'
                      : '⚠ $_emotionError',
                  style: TextStyle(
                    color: _emotionError == null
                        ? Colors.white70
                        : Colors.redAccent,
                    fontSize: 9,
                  ),
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                ),
                const Divider(color: Colors.white24, height: 8),
                const Text(
                  'SIGN (NATURAL)',
                  style: TextStyle(
                    color: Colors.cyanAccent,
                    fontSize: 9,
                    fontWeight: FontWeight.bold,
                    letterSpacing: 1.2,
                  ),
                ),
                const SizedBox(height: 3),
                Text(
                  _bufferState,
                  style: const TextStyle(color: Colors.white70, fontSize: 9),
                ),
                Text(
                  'buf ${_signBuffer.length}f / ${_signBufSpan.toStringAsFixed(1)}s',
                  style: const TextStyle(color: Colors.white70, fontSize: 9),
                ),
                Text(
                  'motion ${_lastMotion.toStringAsFixed(3)}  votes ${_signVoteBuffer.length}/6',
                  style: const TextStyle(color: Colors.white70, fontSize: 9),
                ),
                Text(
                  '🛑 REST blocked: $_restBlockedCount  🟡 weak: $_restWeakCount',
                  style: const TextStyle(
                    color: Colors.redAccent,
                    fontSize: 9,
                    fontWeight: FontWeight.bold,
                  ),
                ),
                const SizedBox(height: 4),
                if (_lastSignProbs.isNotEmpty)
                  ..._topN(
                    _lastSignProbs,
                    3,
                  ).map((e) => _tinyTopLabel(e.$1, e.$2)),
                const SizedBox(height: 2),
                Text(
                  '→ ${_displayLabel(_lastSign)} (${(_lastSignConf * 100).toStringAsFixed(0)}%)',
                  style: const TextStyle(color: Colors.white70, fontSize: 9),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
              ],
            ),
          ),
        ],
      ],
    );
  }

  Widget _jumpChip(String label, Color color, VoidCallback onTap) {
    return GestureDetector(
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.symmetric(vertical: 4),
        decoration: BoxDecoration(
          color: color,
          borderRadius: BorderRadius.circular(4),
        ),
        child: Text(
          label,
          style: const TextStyle(
            color: Colors.white,
            fontSize: 8,
            fontWeight: FontWeight.bold,
          ),
          textAlign: TextAlign.center,
        ),
      ),
    );
  }

  Widget _tinyProb(String label, double p) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 1),
      child: Row(
        children: [
          SizedBox(
            width: 24,
            child: Text(
              label,
              style: const TextStyle(color: Colors.white, fontSize: 9),
            ),
          ),
          SizedBox(
            width: 28,
            child: Text(
              p.toStringAsFixed(2),
              style: const TextStyle(color: Colors.white, fontSize: 9),
            ),
          ),
          Expanded(
            child: LayoutBuilder(
              builder: (_, c) => Stack(
                children: [
                  Container(
                    height: 5,
                    decoration: BoxDecoration(
                      color: Colors.white12,
                      borderRadius: BorderRadius.circular(3),
                    ),
                  ),
                  Container(
                    height: 5,
                    width: c.maxWidth * p.clamp(0.0, 1.0),
                    decoration: BoxDecoration(
                      color: p > 0.4 ? Colors.green : Colors.white38,
                      borderRadius: BorderRadius.circular(3),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  List<(String, double)> _topN(List<double> probs, int n) {
    final indexed = List.generate(probs.length, (i) => (i, probs[i]));
    indexed.sort((a, b) => b.$2.compareTo(a.$2));
    return indexed.take(n).map((e) {
      final label = e.$1 < _signService.labels.length
          ? _signService.labels[e.$1]
          : '?';
      return (label, e.$2);
    }).toList();
  }

  Widget _tinyTopLabel(String label, double p) {
    final display = _displayLabel(label);
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 1),
      child: Row(
        children: [
          Expanded(
            child: Text(
              display.length > 8 ? display.substring(0, 8) : display,
              style: const TextStyle(color: Colors.white, fontSize: 9),
              overflow: TextOverflow.ellipsis,
            ),
          ),
          Text(
            p.toStringAsFixed(2),
            style: TextStyle(
              color: p > 0.15 ? Colors.cyanAccent : Colors.white38,
              fontSize: 9,
              fontWeight: FontWeight.bold,
            ),
          ),
        ],
      ),
    );
  }

  Widget _testChip(String label, bool selected, VoidCallback? onTap) {
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(14),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
        decoration: BoxDecoration(
          color: selected
              ? Colors.cyanAccent.withOpacity(0.85)
              : Colors.white.withOpacity(0.12),
          borderRadius: BorderRadius.circular(14),
        ),
        child: Text(
          label,
          style: TextStyle(
            color: selected ? Colors.black : Colors.white,
            fontSize: 10,
            fontWeight: FontWeight.w800,
          ),
        ),
      ),
    );
  }

  Widget _buildStats() {
    final resOption = kResolutionOptions[_resIndex];
    final spanThreshold = _isFrontCamera ? kMinHandSpanFront : kMinHandSpanBack;
    final spanColor = _lastHandSpan < spanThreshold
        ? Colors.redAccent
        : Colors.yellowAccent;
    return Container(
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(0.7),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(
            'FPS: ${_fps.toStringAsFixed(1)}',
            style: const TextStyle(color: Colors.white, fontSize: 12),
          ),
          Text(
            'Face: ${_lastResult?.faceLandmarks.length ?? 0}',
            style: const TextStyle(color: Colors.white, fontSize: 12),
          ),
          Text(
            'Hands: ${_lastResult?.handLandmarks.length ?? 0}',
            style: const TextStyle(color: Colors.white, fontSize: 12),
          ),
          Text(
            'Latency: ${_lastResult?.inferenceTimeMs ?? 0} ms',
            style: const TextStyle(color: Colors.white, fontSize: 12),
          ),
          Text(
            'Sign infer: $_lastSignMs ms',
            style: const TextStyle(color: Colors.cyanAccent, fontSize: 12),
          ),
          Text(
            'Emo infer: $_lastEmoPredictMs ms (total $_lastEmoTotalMs)',
            style: const TextStyle(color: Colors.pinkAccent, fontSize: 12),
          ),
          Text(
            '☀️ Brightness: ${_lastCropMean.toStringAsFixed(2)} '
            '${_lastCropMean < 0.3
                ? "🌙 DARK"
                : _lastCropMean > 0.7
                ? "☀️☀️ BRIGHT"
                : "✅ OK"}',
            style: TextStyle(
              color: _lastCropMean < 0.3 || _lastCropMean > 0.7
                  ? Colors.orangeAccent
                  : Colors.greenAccent,
              fontSize: 10,
            ),
          ),
          Text(
            '👻 2nd rejected: $_ghostRejectedCount',
            style: const TextStyle(color: Colors.orangeAccent, fontSize: 12),
          ),
          Text(
            'Frame: $_frameSize',
            style: const TextStyle(color: Colors.white70, fontSize: 10),
          ),
          Text(
            '📷 FOV ${_isFrontCamera ? "F" : "B"}: '
            '${_fovNativeDeg.toStringAsFixed(0)}° native '
            '→ ${_fovEffectiveDeg.toStringAsFixed(0)}° eff '
            '(${_zoomNow.toStringAsFixed(2)}x)',
            style: const TextStyle(
              color: Colors.cyanAccent,
              fontSize: 10,
              fontWeight: FontWeight.bold,
            ),
          ),
          Text(
            '🔍 Zoom: ${_zoomNow.toStringAsFixed(2)}x '
            '(range ${_minZoom.toStringAsFixed(1)}–${_maxZoom.toStringAsFixed(1)})',
            style: const TextStyle(color: Colors.cyanAccent, fontSize: 10),
          ),
          Text(
            '📏 Span ${_isFrontCamera ? "F" : "B"}: '
            '${_spanNow.toStringAsFixed(3)} '
            '(min ${spanThreshold.toStringAsFixed(2)})',
            style: TextStyle(
              color: spanColor,
              fontSize: 12,
              fontWeight: FontWeight.bold,
            ),
          ),
          const SizedBox(height: 6),
          InkWell(
            onTap: _isSwitching ? null : _cycleResolution,
            borderRadius: BorderRadius.circular(20),
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
              decoration: BoxDecoration(
                color: Colors.white.withOpacity(0.12),
                borderRadius: BorderRadius.circular(20),
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(resOption.icon, size: 14, color: Colors.cyanAccent),
                  const SizedBox(width: 4),
                  Text(
                    resOption.label,
                    style: const TextStyle(
                      color: Colors.cyanAccent,
                      fontSize: 11,
                      fontWeight: FontWeight.w800,
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 8),
          _testChip(
            _emotionOn ? '😊 EMOTION: ON' : '🚫 EMOTION: OFF',
            _emotionOn,
            _toggleEmotion,
          ),
          if (!_isFrontCamera) ...[
            const SizedBox(height: 8),
            Text(
              'Zoom: $_zoomInfo',
              style: const TextStyle(color: Colors.white70, fontSize: 10),
            ),
            const SizedBox(height: 4),
            SizedBox(
              width: 200,
              child: Wrap(
                spacing: 4,
                runSpacing: 4,
                children: [
                  for (final z in kBackCamZoomSteps)
                    _testChip(
                      '${z.toStringAsFixed(1)}x',
                      (_backZoom - z).abs() < 0.01,
                      _isSwitching ? null : () => _setBackZoom(z),
                    ),
                ],
              ),
            ),
            const SizedBox(height: 6),
            _testChip(
              _mirrorBack ? 'MIRROR: ON' : 'MIRROR: OFF',
              _mirrorBack,
              _toggleMirrorBack,
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildSignPanel() {
    final confPct = (_lastSignConf * 100).toStringAsFixed(0);
    final isRest = _lastSign == kRestClassName;
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(0.75),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(
          color: isRest ? Colors.redAccent : Colors.greenAccent,
          width: 2,
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          Row(
            children: [
              Text(
                isRest ? '🛑 BLOCKED: ' : 'SIGN: ',
                style: TextStyle(
                  color: isRest ? Colors.redAccent : Colors.greenAccent,
                  fontWeight: FontWeight.bold,
                  fontSize: 12,
                ),
              ),
              Expanded(
                child: Text(
                  _displayLabel(_lastSign.toUpperCase()),
                  style: TextStyle(
                    color: isRest ? Colors.redAccent : Colors.white,
                    fontWeight: FontWeight.bold,
                    fontSize: 22,
                  ),
                ),
              ),
              Text(
                '$confPct%',
                style: TextStyle(
                  color: isRest ? Colors.redAccent : Colors.greenAccent,
                ),
              ),
            ],
          ),
          if (_sentenceBuffer.isNotEmpty) ...[
            const SizedBox(height: 6),
            const Divider(color: Colors.white24, height: 1),
            const SizedBox(height: 6),
            Text(
              _sentenceBuffer.map(_displayLabel).join(' '),
              style: const TextStyle(color: Colors.white70, fontSize: 14),
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
            ),
          ],
        ],
      ),
    );
  }
}

// ============================================================
// LANDMARK PAINTER
// ============================================================
class LandmarkPainter extends CustomPainter {
  final List<Landmark> faceLandmarks;
  final List<Landmark> handLandmarks;
  final Size previewSize;
  final bool mirror;
  final bool isFrontCamera;
  final int sensorOrientation;
  final bool showFullHand;
  final bool faceIsGreen;

  LandmarkPainter({
    required this.faceLandmarks,
    required this.handLandmarks,
    required this.previewSize,
    required this.mirror,
    required this.isFrontCamera,
    required this.sensorOrientation,
    required this.showFullHand,
    required this.faceIsGreen,
  });

  static const List<List<int>> _handConnections = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 4],
    [0, 5],
    [5, 6],
    [6, 7],
    [7, 8],
    [5, 9],
    [9, 10],
    [10, 11],
    [11, 12],
    [9, 13],
    [13, 14],
    [14, 15],
    [15, 16],
    [13, 17],
    [17, 18],
    [18, 19],
    [19, 20],
    [0, 17],
  ];

  Offset _rotate(double x, double y) {
    if (isFrontCamera) {
      final t = x;
      return Offset(y, 1.0 - t);
    } else {
      switch (kBackRotationMode) {
        case 0:
          final t = x;
          return Offset(y, 1.0 - t);
        case 1:
          final t = x;
          return Offset(1.0 - y, t);
        case 2:
          return Offset(1.0 - x, 1.0 - y);
        case 3:
          return Offset(x, y);
        default:
          final t = x;
          return Offset(1.0 - y, t);
      }
    }
  }

  Offset _mapFace(Landmark lm, double sw, double sh, double ox, double oy) {
    var p = _rotate(lm.x, lm.y);
    double nx = p.dx, ny = p.dy;
    if (mirror) nx = 1.0 - nx;
    nx += kOffsetShiftX;
    ny += kOffsetShiftY;
    return Offset(nx * sw + ox, ny * sh + oy);
  }

  Offset _mapHand(
    Landmark lm,
    double sw,
    double sh,
    double ox,
    double oy,
    Offset anchor,
    double scale,
  ) {
    final sx = anchor.dx + (lm.x - anchor.dx) * scale;
    final sy = anchor.dy + (lm.y - anchor.dy) * scale;
    var p = _rotate(sx, sy);
    double nx = p.dx, ny = p.dy;
    if (mirror) nx = 1.0 - nx;
    nx += kOffsetShiftX;
    ny += kOffsetShiftY;
    return Offset(nx * sw + ox, ny * sh + oy);
  }

  @override
  void paint(Canvas canvas, Size size) {
    final frameW = kSwapDims ? previewSize.height : previewSize.width;
    final frameH = kSwapDims ? previewSize.width : previewSize.height;

    double scale;
    if (kUseContain) {
      scale = (size.width / frameW) < (size.height / frameH)
          ? (size.width / frameW)
          : (size.height / frameH);
    } else {
      scale = (size.width / frameW) > (size.height / frameH)
          ? (size.width / frameW)
          : (size.height / frameH);
    }

    final scaledW = frameW * scale;
    final scaledH = frameH * scale;
    final offsetX = (size.width - scaledW) / 2;
    final offsetY = (size.height - scaledH) / 2;

    final faceColor = faceIsGreen
        ? Colors.green.withOpacity(kFaceDotOpacity)
        : Colors.lightGreen.withOpacity(kFaceDotOpacity * 0.8);

    final paintFace = Paint()
      ..color = faceColor
      ..style = PaintingStyle.fill;

    if (faceLandmarks.length >= 455) {
      const faceIndices = [10, 234, 152, 454, 1];
      for (final idx in faceIndices) {
        final p = _mapFace(
          faceLandmarks[idx],
          scaledW,
          scaledH,
          offsetX,
          offsetY,
        );
        canvas.drawCircle(p, kFaceDotRadius, paintFace);
        canvas.drawCircle(p, 1.0, Paint()..color = Colors.white);
      }
    }

    final paintHand = Paint()
      ..color = Colors.green
      ..style = PaintingStyle.fill;
    final handLine = Paint()
      ..color = Colors.green.withOpacity(0.7)
      ..strokeWidth = 2.0
      ..style = PaintingStyle.stroke;

    const perHand = 21;
    const double rejectRadius = 0.35;

    for (int h = 0; h + perHand <= handLandmarks.length; h += perHand) {
      final slice = handLandmarks.sublist(h, h + perHand);

      double cx = 0, cy = 0;
      for (final lm in slice) {
        cx += lm.x;
        cy += lm.y;
      }
      cx /= slice.length;
      cy /= slice.length;
      final anchor = Offset(cx, cy);

      if (showFullHand) {
        final pts = <Offset?>[];
        for (final lm in slice) {
          final dx = (lm.x - cx).abs();
          final dy = (lm.y - cy).abs();
          if (dx > rejectRadius || dy > rejectRadius) {
            pts.add(null);
            continue;
          }
          pts.add(
            _mapHand(
              lm,
              scaledW,
              scaledH,
              offsetX,
              offsetY,
              anchor,
              kHandScale,
            ),
          );
        }

        for (final c in _handConnections) {
          final a = pts[c[0]];
          final b = pts[c[1]];
          if (a != null && b != null) canvas.drawLine(a, b, handLine);
        }

        for (int i = 0; i < pts.length; i++) {
          final p = pts[i];
          if (p == null) continue;
          final isTip =
              i == 0 || i == 4 || i == 8 || i == 12 || i == 16 || i == 20;
          canvas.drawCircle(
            p,
            isTip ? kHandTipRadius : kHandJointRadius,
            paintHand,
          );
          if (isTip) canvas.drawCircle(p, 1.5, Paint()..color = Colors.white);
        }
      } else {
        const handIndices = [0, 4, 8, 12, 16, 20];
        for (final idx in handIndices) {
          final lm = slice[idx];
          final dx = (lm.x - cx).abs();
          final dy = (lm.y - cy).abs();
          if (dx > rejectRadius || dy > rejectRadius) continue;

          final p = _mapHand(
            lm,
            scaledW,
            scaledH,
            offsetX,
            offsetY,
            anchor,
            kHandScale,
          );
          canvas.drawCircle(p, kHandTipRadius, paintHand);
          canvas.drawCircle(p, 1.5, Paint()..color = Colors.white);
        }
      }
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => true;
}
