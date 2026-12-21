import 'dart:async';
import 'dart:io';
import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';
import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:permission_handler/permission_handler.dart';
import 'package:hand_landmarker/hand_landmarker.dart';
import 'package:path_provider/path_provider.dart';
import 'package:share_plus/share_plus.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'services/sign_model_service.dart';

// ── Constants ──
const int kSignFeaturesPerFrame = 126;
const int kSignFeatures = 252;
const int kSignFrames = 30;
const int kSignBufferSeconds = 4;
const int kSignMinFramesToPredict = 8;
const int kSignMotionHistoryLen = 10;
const double kSignMotionStartThreshold = 0.015;
const int kSignHandDropDelay = 6;
const double kHandDetectionConfidence = 0.45;
const double kGhostMinSpan = 0.03;
const double kGhostMinRatio = 0.5;
const double kGhostMaxRatio = 2.0;
const int kGhostConfirmFrames = 3;
const double kMinHandSpanFront = 0.12;
const double kMinHandSpanBack = 0.04;
const int kRecordSeconds = 4;
const int kCountdownSeconds = 3;
const double kFullHandMinFps = 20.0;
const int kMaxLabelLen = 30;

String _displayLabel(String raw) => raw.replaceAll('_', ' ');

class LandmarkPoint {
  final double x, y, z;
  const LandmarkPoint(this.x, this.y, this.z);
}

class CaptureScreen extends StatefulWidget {
  const CaptureScreen({super.key});
  @override
  State<CaptureScreen> createState() => _CaptureScreenState();
}

class _CaptureScreenState extends State<CaptureScreen> {
  // ── Camera ──
  CameraController? _controller;
  HandLandmarkerPlugin? _handPlugin;
  StreamSubscription<List<Hand>>? _handSub;
  List<CameraDescription> _cameras = [];
  int _cameraIndex = 0;
  bool _isSwitching = false;
  bool _isProcessing = false;
  int _frameCounter = 0;

  // ── Hand ──
  List<LandmarkPoint> _handLandmarks = [];
  double _lastHandSpan = 0.0;
  bool _handTooSmall = false;

  // 🆕 Actual size of the visible camera preview box (set by LayoutBuilder)
  Size _cameraBoxSize = Size.zero;

  // ── Ghost filter ──
  int _secondOkStreak = 0;
  int _secondMissStreak = 0;
  bool _secondHandActive = false;

  // ── Sign buffer ──
  final List<MapEntry<int, List<double>>> _signBuffer = [];
  List<double>? _lastSignPositions;
  final List<double> _signMotionHistory = [];
  int _signNoHandFrames = 0;

  // ── Sign model (preview only) ──
  final SignModelService _signService = SignModelService();
  bool _signModelReady = false;

  // ── Record state ──
  String _recordLabel = 'GOOD_JOB';
  bool _recordAutoArm = false;
  bool _confirmBeforeSave = true;
  int _recordClipCounter = 0;
  final Map<String, int> _recordCounts = {};
  final TextEditingController _memberController = TextEditingController(
    text: 'unknown',
  );
  String _memberName = 'unknown';
  final Map<String, File> _captureFiles = {};
  Future<void> _writeChain = Future.value();
  List<List<double>>? _pendingSequence;
  String? _pendingLabel;
  bool get _hasPending => _pendingSequence != null;
  String _savePathHint = 'Android/data/.../files/signify_capture/';

  // 🆕 "Type a new label" — same rules as capture_custom_signs.py
  bool _showNewLabelField = false;
  final TextEditingController _newLabelController = TextEditingController();

  // ── Preview for modal ──
  String _previewModelLabel = '—';
  double _previewModelConf = 0.0;

  // ── Countdown / capture window ──
  bool _capturingWindow = false;
  int? _countdownValue;
  Timer? _countdownTimer;
  Timer? _captureWindowTimer;
  DateTime? _captureStartTime;

  // ── FPS ──
  int _framesSinceFps = 0;
  int _lastFpsTime = DateTime.now().millisecondsSinceEpoch;
  double _fps = 0;
  int _lastUiMs = 0;

  bool get _isFrontCamera =>
      _cameras.isNotEmpty &&
      _cameras[_cameraIndex].lensDirection == CameraLensDirection.front;
  double get _minHandSpan =>
      _isFrontCamera ? kMinHandSpanFront : kMinHandSpanBack;

  bool get _showFullHandPts => _fps >= kFullHandMinFps;

  /// 🆕 Same normalization as capture_custom_signs.py:
  /// upper-case + spaces → underscores.
  String _normalizeNewLabel(String raw) =>
      raw.trim().toUpperCase().replaceAll(RegExp(r'\s+'), '_');

  /// 🆕 Counter key = trimmed label. Fixes `"NINE "` (trailing space in
  /// labels.json) vs `"NINE"` from the file scan. Everything else is unaffected.
  String _countKey(String label) => label.trim();

  @override
  void initState() {
    super.initState();
    _init();
  }

  Future<void> _init() async {
    final prefs = await SharedPreferences.getInstance();
    final n = prefs.getString('member_name');
    if (n != null && n.isNotEmpty) {
      _memberController.text = n;
      _memberName = n;
    }

    try {
      await _signService.load();
      _signModelReady = true;
    } catch (e) {
      debugPrint('Sign model load failed: $e');
    }

    await _startCamera();
    await _scanExistingCaptureFiles();
  }

  Future<void> _startCamera() async {
    final status = await Permission.camera.request();
    if (status != PermissionStatus.granted) return;

    if (_cameras.isEmpty) {
      _cameras = await availableCameras();
      _cameraIndex = _cameras.indexWhere(
        (c) => c.lensDirection == CameraLensDirection.front,
      );
      if (_cameraIndex < 0) _cameraIndex = 0;
    }

    if (_controller != null) {
      try {
        await _controller!.dispose();
      } catch (_) {}
      _controller = null;
    }

    _controller = CameraController(
      _cameras[_cameraIndex],
      ResolutionPreset.low,
      enableAudio: false,
    );

    try {
      await _controller!.initialize();
    } catch (e) {
      debugPrint('Camera init failed: $e');
      return;
    }

    // Back camera default 1.0x
    try {
      final minZ = await _controller!.getMinZoomLevel();
      final maxZ = await _controller!.getMaxZoomLevel();
      await _controller!.setZoomLevel(1.0.clamp(minZ, maxZ).toDouble());
    } catch (_) {}

    _handPlugin ??= HandLandmarkerPlugin.create(
      numHands: 2,
      minHandDetectionConfidence: kHandDetectionConfidence,
      delegate: HandLandmarkerDelegate.gpu,
    );

    _handSub ??= _handPlugin!.landmarkStream.listen(_onHands);

    if (mounted) setState(() => _isSwitching = false);
    _controller!.startImageStream(_processImage);
  }

  /// 🆕 Visible normalized rect of the sensor frame after BoxFit.cover crop.
  Rect _visibleNormRect() {
    final pv = _controller?.value.previewSize;
    if (pv == null) return const Rect.fromLTRB(0, 0, 1, 1);

    // The preview child is SizedBox(width: pv.height, height: pv.width).
    final childW = pv.height; // portrait width after rotation
    final childH = pv.width; // portrait height after rotation

    final bw = _cameraBoxSize.width;
    final bh = _cameraBoxSize.height;
    if (bw <= 0 || bh <= 0) return const Rect.fromLTRB(0, 0, 1, 1);

    final scale = math.max(bw / childW, bh / childH);
    final visW = (bw / (scale * childW)).clamp(0.0, 1.0);
    final visH = (bh / (scale * childH)).clamp(0.0, 1.0);

    final x0 = (1 - visW) / 2;
    final y0 = (1 - visH) / 2;
    return Rect.fromLTRB(x0, y0, 1 - x0, 1 - y0);
  }

  /// 🆕 Hand centroid in the same oriented normalized coords used by the
  /// model/painter (front: 1-y, 1-x ; back: 1-y, x).
  Offset _orientedCentroid(List<dynamic> lm) {
    double sx = 0, sy = 0;
    for (final p in lm) {
      sx += p.x as double;
      sy += p.y as double;
    }
    sx /= lm.length;
    sy /= lm.length;

    if (_isFrontCamera) {
      return Offset(1.0 - sy, 1.0 - sx);
    } else {
      return Offset(1.0 - sy, sx);
    }
  }

  /// 🆕 True only if the hand's centroid is inside the visible preview.
  bool _handIsInVisibleArea(List<dynamic> landmarks) {
    final rect = _visibleNormRect().inflate(0.02); // small edge tolerance
    final c = _orientedCentroid(landmarks);
    return rect.contains(c);
  }

  void _onHands(List<Hand> hands) {
    // 🆕 Only accept hands that are inside the VISIBLE preview area.
    // BoxFit.cover crops part of the sensor frame; hands in the hidden part
    // must not feed the sign buffer / auto-arm.
    final visibleHands = hands
        .where((h) => _handIsInVisibleArea(h.landmarks))
        .toList();

    final lms = <LandmarkPoint>[];
    if (visibleHands.isNotEmpty) {
      final h0 = visibleHands[0].landmarks;
      for (final lm in h0) {
        lms.add(LandmarkPoint(lm.x, lm.y, lm.z));
      }

      bool addSecond = false;
      if (visibleHands.length > 1) {
        final h1 = visibleHands[1].landmarks;
        final double dx = h0[0].x - h1[0].x;
        final double dy = h0[0].y - h1[0].y;
        final double dist = math.sqrt(dx * dx + dy * dy);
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
      } else {
        _secondMissStreak++;
        _secondOkStreak = 0;
        if (_secondMissStreak >= kGhostConfirmFrames) {
          _secondHandActive = false;
        }
      }
      if (addSecond) {
        for (final lm in visibleHands[1].landmarks) {
          lms.add(LandmarkPoint(lm.x, lm.y, lm.z));
        }
      }
    } else {
      _secondOkStreak = 0;
      _secondMissStreak = 0;
      _secondHandActive = false;
    }
    _handLandmarks = lms;

    if (lms.length >= 21) {
      final span = _handSpan(lms.sublist(0, 21));
      _lastHandSpan = span;
      _handTooSmall = span < _minHandSpan;
    } else {
      _lastHandSpan = 0;
      _handTooSmall = false;
    }
  }

  double _handSpan(List<dynamic> lm) {
    final double dx = lm[0].x - lm[9].x;
    final double dy = lm[0].y - lm[9].y;
    return math.sqrt(dx * dx + dy * dy);
  }

  Future<void> _processImage(CameraImage image) async {
    if (_isProcessing || _isSwitching) return;
    _isProcessing = true;
    _frameCounter++;

    try {
      try {
        _handPlugin?.processFrame(
          image,
          _controller!.description.sensorOrientation,
        );
      } catch (_) {}

      _framesSinceFps++;
      final now = DateTime.now().millisecondsSinceEpoch;
      if (now - _lastFpsTime > 1000) {
        _fps = _framesSinceFps * 1000 / (now - _lastFpsTime);
        _framesSinceFps = 0;
        _lastFpsTime = now;
      }

      if (_signModelReady) _updateSignStream();

      if (mounted && (now - _lastUiMs) >= 80) {
        _lastUiMs = now;
        setState(() {});
      }
    } finally {
      _isProcessing = false;
    }
  }

  void _updateSignStream() {
    if (_hasPending) return;
    if (_countdownValue != null) return;

    final nowMs = DateTime.now().millisecondsSinceEpoch;
    _signBuffer.removeWhere((e) => nowMs - e.key > kSignBufferSeconds * 1000);

    if (_handLandmarks.isEmpty) {
      _signNoHandFrames++;
      if (_signNoHandFrames >= kSignHandDropDelay) {
        if (_capturingWindow) return;
        if (_recordAutoArm) _tryAutoSave('auto_hand_drop');
        _signBuffer.clear();
        _lastSignPositions = null;
        _signMotionHistory.clear();
      }
      return;
    }
    _signNoHandFrames = 0;

    final frame = List<double>.filled(kSignFeaturesPerFrame, 0.0);
    final handCount = _handLandmarks.length ~/ 21;
    for (int h = 0; h < math.min(handCount, 2); h++) {
      for (int i = 0; i < 21; i++) {
        final lm = _handLandmarks[h * 21 + i];
        final base = h * 63 + i * 3;
        double lx, ly;
        if (_isFrontCamera) {
          lx = 1.0 - lm.y;
          ly = 1.0 - lm.x;
        } else {
          lx = 1.0 - lm.y;
          ly = lm.x;
        }
        frame[base + 0] = lx;
        frame[base + 1] = ly;
        frame[base + 2] = lm.z;
      }
    }

    if (_capturingWindow) {
      _signBuffer.add(MapEntry(nowMs, frame));
      _lastSignPositions = frame;
      return;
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
    _lastSignPositions = frame;

    _signMotionHistory.add(motion);
    if (_signMotionHistory.length > kSignMotionHistoryLen) {
      _signMotionHistory.removeAt(0);
    }

    final anyMotion = _signMotionHistory.any(
      (m) => m > kSignMotionStartThreshold,
    );
    if (!anyMotion) {
      if (_recordAutoArm) _tryAutoSave('auto_still');
      _signBuffer.clear();
      return;
    }

    _signBuffer.add(MapEntry(nowMs, frame));
  }

  void _tryAutoSave(String trigger) {
    final seq = _buildSequenceFromBuffer();
    if (seq == null) return;
    if (_confirmBeforeSave) {
      _showConfirm(seq);
    } else {
      _saveClip(_recordLabel, seq, trigger);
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

    final sampled = <List<double>>[];
    int lo = 0;
    for (int i = 0; i < kSignFrames; i++) {
      final targetTs = tMin + ((tMax - tMin) * i / (kSignFrames - 1)).round();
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
    for (int i = 0; i < kSignFrames; i++) {
      final frame = List<double>.filled(kSignFeatures, 0.0);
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

  void _showConfirm(List<List<double>> seq) {
    final result = _signService.predict(seq);
    if (result != null) {
      _previewModelLabel = result.$1;
      _previewModelConf = result.$2;
    } else {
      _previewModelLabel = '—';
      _previewModelConf = 0.0;
    }
    setState(() {
      _pendingSequence = seq;
      _pendingLabel = _recordLabel;
    });
  }

  void _startCountdown() {
    if (_countdownValue != null || _capturingWindow || _hasPending) return;
    setState(() => _countdownValue = kCountdownSeconds);
    _countdownTimer?.cancel();
    _countdownTimer = Timer.periodic(const Duration(seconds: 1), (timer) {
      if (!mounted) {
        timer.cancel();
        return;
      }
      final cur = _countdownValue;
      if (cur == null) {
        timer.cancel();
        return;
      }
      if (cur <= 1) {
        timer.cancel();
        _countdownTimer = null;
        setState(() => _countdownValue = null);
        _startCaptureWindow();
      } else {
        setState(() => _countdownValue = cur - 1);
      }
    });
  }

  void _startCaptureWindow() {
    _signBuffer.clear();
    _lastSignPositions = null;
    _signMotionHistory.clear();
    _signNoHandFrames = 0;
    _capturingWindow = true;
    _captureStartTime = DateTime.now();
    _captureWindowTimer?.cancel();
    _captureWindowTimer = Timer(const Duration(seconds: kRecordSeconds), () {
      if (!mounted) return;
      _endCaptureWindow();
    });
    setState(() {});
  }

  void _endCaptureWindow() {
    _capturingWindow = false;
    _captureStartTime = null;
    _captureWindowTimer?.cancel();
    _captureWindowTimer = null;

    final seq = _buildSequenceFromBuffer();
    if (seq == null) {
      if (mounted) {
        setState(() {});
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('❌ Not enough motion — try again'),
            duration: Duration(milliseconds: 1500),
          ),
        );
      }
      return;
    }
    _showConfirm(seq);
  }

  double _captureRemaining() {
    final start = _captureStartTime;
    if (start == null) return 0.0;
    final elapsed = DateTime.now().difference(start).inMilliseconds / 1000.0;
    return (kRecordSeconds - elapsed).clamp(0.0, kRecordSeconds.toDouble());
  }

  void _acceptPending() {
    final seq = _pendingSequence;
    final label = _pendingLabel;
    if (seq == null || label == null) return;
    _saveClip(label, seq, 'confirm');
    setState(() {
      _pendingSequence = null;
      _pendingLabel = null;
      _previewModelLabel = '—';
      _previewModelConf = 0.0;
    });
    _signBuffer.clear();
    _lastSignPositions = null;
    _signMotionHistory.clear();
  }

  void _redoPending() {
    setState(() {
      _pendingSequence = null;
      _pendingLabel = null;
      _previewModelLabel = '—';
      _previewModelConf = 0.0;
    });
    _signBuffer.clear();
    _lastSignPositions = null;
    _signMotionHistory.clear();
  }

  void _skipPending() {
    setState(() {
      _pendingSequence = null;
      _pendingLabel = null;
      _previewModelLabel = '—';
      _previewModelConf = 0.0;
    });
    _signBuffer.clear();
    _lastSignPositions = null;
    _signMotionHistory.clear();
  }

  // ── File ops ──
  String _encodeSequenceBase64(List<List<double>> sequence) {
    final flat = <double>[];
    for (final row in sequence) {
      flat.addAll(row);
    }
    return base64Encode(Float32List.fromList(flat).buffer.asUint8List());
  }

  Future<void> _enqueueWrite(Future<void> Function() fn) {
    _writeChain = _writeChain.then<void>((_) async {
      try {
        await fn();
      } catch (e) {
        debugPrint('❌ capture write error: $e');
      }
    });
    return _writeChain;
  }

  Future<Directory> _captureDir() async {
    final baseDir =
        await getExternalStorageDirectory() ??
        await getApplicationDocumentsDirectory();
    final capDir = Directory('${baseDir.path}/signify_capture');
    if (!await capDir.exists()) await capDir.create(recursive: true);
    return capDir;
  }

  Future<File> _getCaptureFileFor(String member, String cam) async {
    final safe = member.replaceAll(RegExp(r'[^a-zA-Z0-9_-]'), '_');
    final key = '${safe}_$cam';
    final existing = _captureFiles[key];
    if (existing != null && await existing.exists()) return existing;
    final capDir = await _captureDir();
    final f = File('${capDir.path}/$key.txt');
    _captureFiles[key] = f;
    return f;
  }

  Future<File> _getCaptureFile() async {
    final cam = _isFrontCamera ? 'front' : 'back';
    return _getCaptureFileFor(_memberName, cam);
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
    }
  }

  void _saveClip(String label, List<List<double>> sequence, String trigger) {
    final clipIndex = _recordClipCounter + 1;
    _recordClipCounter = clipIndex;
    final key = _countKey(label);
    _recordCounts[key] = (_recordCounts[key] ?? 0) + 1;

    final memberAtSave = _memberName;
    final cam = _isFrontCamera ? 'front' : 'back';

    final b64 = _encodeSequenceBase64(sequence);
    final clipId = DateTime.now().microsecondsSinceEpoch;

    final buf = StringBuffer();
    buf.writeln('===CLIP_START===');
    buf.writeln('label=$label');
    buf.writeln('member=$memberAtSave');
    buf.writeln('cam=$cam');
    buf.writeln('clip_id=$clipId');
    buf.writeln('zoom=1.00');
    buf.writeln('frames=${sequence.length}');
    buf.writeln('features=${sequence[0].length}');
    buf.writeln('clip_index=$clipIndex');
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
      final f = await _getCaptureFileFor(memberAtSave, cam);
      await f.writeAsString(payload, mode: FileMode.append, flush: true);
      debugPrint('💾 clip #$clipIndex → ${f.path}');
    });

    if (mounted) {
      setState(() {});
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            '💾 #$clipIndex  ${_displayLabel(label)}  '
            '(${_recordCounts[key]} total)',
          ),
          duration: const Duration(milliseconds: 900),
        ),
      );
    }
  }

  /// 🆕 Undo the LAST clip of the CURRENTLY SELECTED label (not the newest
  /// overall). Only that label's last block is removed from the current
  /// camera's .txt — all other clips stay in place and keep their order.
  Future<void> _undoLastClip() async {
    final targetLabel = _recordLabel;
    String? removedLabel;

    await _enqueueWrite(() async {
      final f = await _getCaptureFile();
      if (!await f.exists()) return;
      final text = await f.readAsString();

      const startMark = '===CLIP_START===';
      const endMark = '===CLIP_END===';
      final labelRe = RegExp(r'^label=(.+)$', multiLine: true);

      // Walk backwards through CLIP_START markers; take the first COMPLETE
      // block whose label == the selected label.
      int searchFrom = text.length;
      int? cutStart;
      int? cutEnd;

      while (searchFrom > 0) {
        final s = text.lastIndexOf(startMark, searchFrom - 1);
        if (s < 0) break;

        final e = text.indexOf(endMark, s);
        if (e >= 0) {
          int blockEnd = e + endMark.length;
          // Include the trailing newline if present (keeps the file tidy).
          if (blockEnd < text.length && text[blockEnd] == '\r') blockEnd++;
          if (blockEnd < text.length && text[blockEnd] == '\n') blockEnd++;

          final block = text.substring(s, blockEnd);
          final lbl = labelRe.firstMatch(block)?.group(1)?.trim();
          if (lbl == targetLabel.trim()) {
            cutStart = s;
            cutEnd = blockEnd;
            removedLabel = targetLabel;
            break;
          }
        }
        searchFrom = s;
      }

      if (cutStart == null || cutEnd == null) return;

      // Remove ONLY that block; keep everything before and after intact.
      await f.writeAsString(
        text.substring(0, cutStart) + text.substring(cutEnd),
        flush: true,
      );
    });

    if (removedLabel != null) {
      final key = _countKey(removedLabel!);
      _recordCounts[key] = math.max(0, (_recordCounts[key] ?? 0) - 1);
      _recordClipCounter = math.max(0, _recordClipCounter - 1);

      if (mounted) {
        setState(() {});
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              '↩️ Undid last ${_displayLabel(removedLabel!)} clip  '
              '(${_recordCounts[key] ?? 0} left)',
            ),
            duration: const Duration(milliseconds: 900),
          ),
        );
      }
    } else if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text('No ${_displayLabel(targetLabel)} clips to undo'),
          duration: const Duration(milliseconds: 900),
        ),
      );
    }
  }

  Future<void> _shareCaptureFile() async {
    final files = <XFile>[];
    final capDir = await _captureDir();
    await for (final f in capDir.list()) {
      if (f is File && f.path.endsWith('.txt')) files.add(XFile(f.path));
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

  /// 🆕 Apply the typed label — auto uppercase, spaces → underscores.
  void _applyNewLabel() {
    final normalized = _normalizeNewLabel(_newLabelController.text);
    if (normalized.isEmpty) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Type a label name first'),
            duration: Duration(milliseconds: 1200),
          ),
        );
      }
      return;
    }
    if (normalized.length > kMaxLabelLen) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Label too long — max $kMaxLabelLen chars'),
            duration: Duration(milliseconds: 1200),
          ),
        );
      }
      return;
    }
    setState(() {
      _recordLabel = normalized;
      _showNewLabelField = false;
      _newLabelController.clear();
    });
  }

  Future<void> _switchCamera() async {
    if (_isSwitching || _cameras.length < 2 || _hasPending) return;
    setState(() {
      _isSwitching = true;
      _handLandmarks = [];
      _signBuffer.clear();
      _lastSignPositions = null;
      _signMotionHistory.clear();
    });
    try {
      await _controller?.stopImageStream();
    } catch (_) {}
    _cameraIndex = (_cameraIndex + 1) % _cameras.length;
    await _startCamera();
  }

  Future<void> _releaseCamera() async {
    _countdownTimer?.cancel();
    _captureWindowTimer?.cancel();

    try {
      await _handSub?.cancel();
    } catch (_) {}
    _handSub = null;

    try {
      await _controller?.stopImageStream();
    } catch (_) {}
    try {
      await _controller?.dispose();
    } catch (_) {}
    _controller = null;

    try {
      _handPlugin?.dispose();
    } catch (_) {}
    _handPlugin = null;
  }

  @override
  void dispose() {
    _countdownTimer?.cancel();
    _captureWindowTimer?.cancel();
    _handSub?.cancel();
    _controller?.dispose();
    _handPlugin?.dispose();
    _signService.dispose();
    _memberController.dispose();
    _newLabelController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final ctrl = _controller;
    if (ctrl == null || !ctrl.value.isInitialized) {
      return const Scaffold(body: Center(child: CircularProgressIndicator()));
    }

    return PopScope(
      canPop: false,
      onPopInvokedWithResult: (bool didPop, Object? result) async {
        if (didPop) return;
        await _releaseCamera();
        if (mounted) Navigator.of(context).pop();
      },
      child: Scaffold(
        backgroundColor: Colors.black,
        appBar: AppBar(
          title: Text(
            'Signify Capture — $_memberName (${_isFrontCamera ? "F" : "B"})',
            style: const TextStyle(fontSize: 14),
          ),
          actions: [
            IconButton(
              icon: const Icon(Icons.cameraswitch),
              onPressed: _isSwitching ? null : _switchCamera,
              tooltip: 'Flip camera',
            ),
          ],
        ),
        body: Stack(
          children: [
            Column(
              children: [
                // ── Camera preview ──
                Expanded(
                  flex: 5,
                  // 🆕 LayoutBuilder captures the visible preview box size
                  // so _visibleNormRect() can compute the BoxFit.cover crop.
                  child: LayoutBuilder(
                    builder: (context, constraints) {
                      _cameraBoxSize = constraints.biggest;
                      return Stack(
                        fit: StackFit.expand,
                        children: [
                          ClipRect(
                            child: FittedBox(
                              fit: BoxFit.cover,
                              child: SizedBox(
                                width: ctrl.value.previewSize!.height,
                                height: ctrl.value.previewSize!.width,
                                child: CameraPreview(ctrl),
                              ),
                            ),
                          ),
                          if (_handLandmarks.isNotEmpty)
                            IgnorePointer(
                              child: CustomPaint(
                                painter: _HandPainter(
                                  handLandmarks: _handLandmarks,
                                  previewSize: ctrl.value.previewSize!,
                                  isFrontCamera: _isFrontCamera,
                                  showFullHand: _showFullHandPts,
                                ),
                              ),
                            ),
                          if (_handTooSmall && _lastHandSpan > 0)
                            Positioned(
                              bottom: 10,
                              left: 0,
                              right: 0,
                              child: Center(
                                child: Container(
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 14,
                                    vertical: 6,
                                  ),
                                  decoration: BoxDecoration(
                                    color: Colors.orange.withOpacity(0.9),
                                    borderRadius: BorderRadius.circular(16),
                                  ),
                                  child: const Text(
                                    '✋ Move closer',
                                    style: TextStyle(
                                      color: Colors.white,
                                      fontWeight: FontWeight.bold,
                                      fontSize: 12,
                                    ),
                                  ),
                                ),
                              ),
                            ),
                          // FPS + status
                          Positioned(
                            top: 8,
                            left: 8,
                            child: Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 8,
                                vertical: 4,
                              ),
                              decoration: BoxDecoration(
                                color: Colors.black54,
                                borderRadius: BorderRadius.circular(10),
                              ),
                              child: Text(
                                '${_fps.toStringAsFixed(0)} fps · '
                                '${_handLandmarks.length ~/ 21} hand(s)',
                                style: const TextStyle(
                                  color: Colors.white,
                                  fontSize: 11,
                                  fontWeight: FontWeight.bold,
                                ),
                              ),
                            ),
                          ),
                          // Countdown
                          if (_countdownValue != null)
                            Positioned.fill(
                              child: Container(
                                color: Colors.black54,
                                child: Center(
                                  child: Text(
                                    '$_countdownValue',
                                    style: const TextStyle(
                                      color: Colors.white,
                                      fontSize: 140,
                                      fontWeight: FontWeight.bold,
                                    ),
                                  ),
                                ),
                              ),
                            ),
                          // Recording banner
                          if (_capturingWindow)
                            Positioned(
                              top: 40,
                              left: 0,
                              right: 0,
                              child: Center(
                                child: Container(
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 18,
                                    vertical: 8,
                                  ),
                                  decoration: BoxDecoration(
                                    color: Colors.red,
                                    borderRadius: BorderRadius.circular(18),
                                  ),
                                  child: Text(
                                    '🔴 REC ${_captureRemaining().toStringAsFixed(1)}s',
                                    style: const TextStyle(
                                      color: Colors.white,
                                      fontWeight: FontWeight.bold,
                                      fontSize: 14,
                                    ),
                                  ),
                                ),
                              ),
                            ),
                        ],
                      );
                    },
                  ),
                ),
                // ── Record panel ──
                Expanded(
                  flex: 5,
                  child: Container(
                    color: const Color(0xFF1A1A1A),
                    child: SingleChildScrollView(
                      padding: const EdgeInsets.all(12),
                      child: _buildRecordPanel(),
                    ),
                  ),
                ),
              ],
            ),
            if (_hasPending) _buildConfirmOverlay(),
          ],
        ),
      ),
    );
  }

  Widget _buildConfirmOverlay() {
    final matched = _previewModelLabel == (_pendingLabel ?? '');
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
                      'model: ${_displayLabel(_previewModelLabel)} '
                      '(${(_previewModelConf * 100).toStringAsFixed(0)}%)',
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

  Widget _buildRecordPanel() {
    final bool isKnownLabel = _signService.labels.contains(_recordLabel);
    final String newLabelPreview = _normalizeNewLabel(_newLabelController.text);
    final int currentLabelCount = _recordCounts[_countKey(_recordLabel)] ?? 0;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        // Member name
        Row(
          children: [
            const Text(
              'MEMBER: ',
              style: TextStyle(color: Colors.amber, fontSize: 11),
            ),
            Expanded(
              child: TextField(
                controller: _memberController,
                style: const TextStyle(color: Colors.white, fontSize: 12),
                decoration: const InputDecoration(
                  isDense: true,
                  contentPadding: EdgeInsets.symmetric(
                    horizontal: 6,
                    vertical: 4,
                  ),
                  border: OutlineInputBorder(),
                ),
                onChanged: (v) {
                  final n = v.trim().isEmpty ? 'unknown' : v.trim();
                  if (n == _memberName) return;
                  _memberName = n;
                  _captureFiles.clear();
                  SharedPreferences.getInstance().then(
                    (p) => p.setString('member_name', n),
                  );
                  _scanExistingCaptureFiles();
                },
              ),
            ),
          ],
        ),
        const SizedBox(height: 8),
        // Label picker
        Row(
          children: [
            GestureDetector(
              onTap: () => _cycleRecordLabel(-1),
              child: Container(
                padding: const EdgeInsets.all(6),
                color: Colors.white24,
                child: const Icon(
                  Icons.chevron_left,
                  color: Colors.white,
                  size: 20,
                ),
              ),
            ),
            Expanded(
              child: Container(
                padding: const EdgeInsets.symmetric(vertical: 8),
                color: Colors.black45,
                alignment: Alignment.center,
                child: Text(
                  '${_displayLabel(_recordLabel)}'
                  '${isKnownLabel ? '' : '  ⚠ NEW'}',
                  style: const TextStyle(
                    color: Colors.yellowAccent,
                    fontSize: 15,
                    fontWeight: FontWeight.bold,
                  ),
                  overflow: TextOverflow.ellipsis,
                  maxLines: 1,
                ),
              ),
            ),
            GestureDetector(
              onTap: () => _cycleRecordLabel(1),
              child: Container(
                padding: const EdgeInsets.all(6),
                color: Colors.white24,
                child: const Icon(
                  Icons.chevron_right,
                  color: Colors.white,
                  size: 20,
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 4),
        // Jump chips
        Row(
          children: [
            Expanded(
              child: _chip('FSL', Colors.blueGrey, () => _jumpToLabel(0)),
            ),
            const SizedBox(width: 4),
            Expanded(
              child: _chip('REST', Colors.redAccent, () => _jumpToLabel(105)),
            ),
            const SizedBox(width: 4),
            Expanded(
              child: _chip('CUST', Colors.teal, () => _jumpToLabel(106)),
            ),
          ],
        ),
        const SizedBox(height: 6),
        // 🆕 Type a new label (not yet in labels.json)
        GestureDetector(
          onTap: () => setState(() {
            _showNewLabelField = !_showNewLabelField;
            if (!_showNewLabelField) _newLabelController.clear();
          }),
          child: Container(
            width: double.infinity,
            padding: const EdgeInsets.symmetric(vertical: 6),
            decoration: BoxDecoration(
              color: Colors.white12,
              borderRadius: BorderRadius.circular(4),
            ),
            child: Text(
              _showNewLabelField
                  ? '▲ Cancel new label'
                  : '＋ Type new label (not in list)',
              style: const TextStyle(
                color: Colors.amber,
                fontSize: 10,
                fontWeight: FontWeight.bold,
              ),
              textAlign: TextAlign.center,
            ),
          ),
        ),
        if (_showNewLabelField) ...[
          const SizedBox(height: 4),
          TextField(
            controller: _newLabelController,
            autofocus: true,
            maxLength: kMaxLabelLen,
            style: const TextStyle(color: Colors.white, fontSize: 12),
            textCapitalization: TextCapitalization.characters,
            decoration: const InputDecoration(
              isDense: true,
              counterText: '',
              hintText: 'e.g. NEW SIGN (auto UPPER + _)',
              hintStyle: TextStyle(color: Colors.white38, fontSize: 10),
              contentPadding: EdgeInsets.symmetric(horizontal: 6, vertical: 6),
              border: OutlineInputBorder(),
            ),
            onChanged: (_) => setState(() {}),
            onSubmitted: (_) => _applyNewLabel(),
          ),
          const SizedBox(height: 3),
          Text(
            'Will save as: $newLabelPreview',
            style: const TextStyle(
              color: Colors.cyanAccent,
              fontSize: 10,
              fontWeight: FontWeight.bold,
            ),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
          const SizedBox(height: 3),
          GestureDetector(
            onTap: _applyNewLabel,
            child: Container(
              width: double.infinity,
              padding: const EdgeInsets.symmetric(vertical: 7),
              decoration: BoxDecoration(
                color: Colors.deepOrange,
                borderRadius: BorderRadius.circular(4),
              ),
              child: const Text(
                '✓ USE THIS LABEL',
                style: TextStyle(
                  color: Colors.white,
                  fontSize: 10,
                  fontWeight: FontWeight.bold,
                ),
                textAlign: TextAlign.center,
              ),
            ),
          ),
        ],
        const SizedBox(height: 8),
        // START 4s COUNTDOWN (primary)
        GestureDetector(
          onTap: _startCountdown,
          child: Container(
            width: double.infinity,
            padding: const EdgeInsets.symmetric(vertical: 12),
            decoration: BoxDecoration(
              color: _countdownValue != null || _capturingWindow
                  ? Colors.grey
                  : Colors.deepOrange,
              borderRadius: BorderRadius.circular(8),
            ),
            child: Text(
              _countdownValue != null
                  ? '▶ COUNTDOWN $_countdownValue...'
                  : _capturingWindow
                  ? '🔴 RECORDING ${_captureRemaining().toStringAsFixed(1)}s'
                  : '▶ START 4s COUNTDOWN',
              style: const TextStyle(
                color: Colors.white,
                fontSize: 14,
                fontWeight: FontWeight.bold,
              ),
              textAlign: TextAlign.center,
            ),
          ),
        ),
        const SizedBox(height: 6),
        // Secondary controls
        Row(
          children: [
            Expanded(
              child: GestureDetector(
                onTap: () => setState(() => _recordAutoArm = !_recordAutoArm),
                child: Container(
                  padding: const EdgeInsets.symmetric(vertical: 8),
                  decoration: BoxDecoration(
                    color: _recordAutoArm ? Colors.redAccent : Colors.white24,
                    borderRadius: BorderRadius.circular(6),
                  ),
                  child: Text(
                    _recordAutoArm ? '● ARM ON' : 'ARM AUTO',
                    style: const TextStyle(
                      color: Colors.white,
                      fontSize: 11,
                      fontWeight: FontWeight.bold,
                    ),
                    textAlign: TextAlign.center,
                  ),
                ),
              ),
            ),
            const SizedBox(width: 6),
            Expanded(
              child: GestureDetector(
                onTap: () =>
                    setState(() => _confirmBeforeSave = !_confirmBeforeSave),
                child: Container(
                  padding: const EdgeInsets.symmetric(vertical: 8),
                  decoration: BoxDecoration(
                    color: _confirmBeforeSave ? Colors.purple : Colors.white24,
                    borderRadius: BorderRadius.circular(6),
                  ),
                  child: Text(
                    _confirmBeforeSave ? '✓ CONFIRM ON' : 'CONFIRM OFF',
                    style: const TextStyle(
                      color: Colors.white,
                      fontSize: 11,
                      fontWeight: FontWeight.bold,
                    ),
                    textAlign: TextAlign.center,
                  ),
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 6),
        // UNDO / SHARE
        Row(
          children: [
            Expanded(
              child: GestureDetector(
                onTap: _undoLastClip,
                child: Container(
                  padding: const EdgeInsets.symmetric(vertical: 8),
                  decoration: BoxDecoration(
                    color: Colors.orange.shade700,
                    borderRadius: BorderRadius.circular(6),
                  ),
                  child: const Text(
                    '↩ UNDO',
                    style: TextStyle(
                      color: Colors.white,
                      fontSize: 11,
                      fontWeight: FontWeight.bold,
                    ),
                    textAlign: TextAlign.center,
                  ),
                ),
              ),
            ),
            const SizedBox(width: 6),
            Expanded(
              child: GestureDetector(
                onTap: _shareCaptureFile,
                child: Container(
                  padding: const EdgeInsets.symmetric(vertical: 8),
                  decoration: BoxDecoration(
                    color: Colors.blueAccent,
                    borderRadius: BorderRadius.circular(6),
                  ),
                  child: const Text(
                    '📤 SHARE',
                    style: TextStyle(
                      color: Colors.white,
                      fontSize: 11,
                      fontWeight: FontWeight.bold,
                    ),
                    textAlign: TextAlign.center,
                  ),
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 8),
        // Counter + path
        Text(
          'this label: $currentLabelCount   ·   total: $_recordClipCounter',
          style: const TextStyle(
            color: Colors.white,
            fontSize: 12,
            fontWeight: FontWeight.bold,
          ),
        ),
        const SizedBox(height: 2),
        Text(
          _savePathHint,
          style: const TextStyle(color: Colors.white38, fontSize: 9),
        ),
        const SizedBox(height: 4),
        Text(
          'buffer: ${_signBuffer.length}f · '
          'fps: ${_fps.toStringAsFixed(0)}',
          style: const TextStyle(color: Colors.white54, fontSize: 10),
        ),
      ],
    );
  }

  Widget _chip(String label, Color color, VoidCallback onTap) {
    return GestureDetector(
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.symmetric(vertical: 6),
        decoration: BoxDecoration(
          color: color,
          borderRadius: BorderRadius.circular(4),
        ),
        child: Text(
          label,
          style: const TextStyle(
            color: Colors.white,
            fontSize: 10,
            fontWeight: FontWeight.bold,
          ),
          textAlign: TextAlign.center,
        ),
      ),
    );
  }
}

// ════════════════════════════════════════════════════════════════════
// HAND PAINTER — 21 pts + skeleton when FPS ≥ 20, 6 dots when below
// ════════════════════════════════════════════════════════════════════
class _HandPainter extends CustomPainter {
  final List<LandmarkPoint> handLandmarks;
  final Size previewSize;
  final bool isFrontCamera;
  final bool showFullHand;

  _HandPainter({
    required this.handLandmarks,
    required this.previewSize,
    required this.isFrontCamera,
    required this.showFullHand,
  });

  static const _connections = [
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
  static const _minimalIndices = [0, 4, 8, 12, 16, 20];

  Offset _rotate(double x, double y) {
    if (isFrontCamera) return Offset(y, 1.0 - x);
    return Offset(1.0 - y, x);
  }

  @override
  void paint(Canvas canvas, Size size) {
    final frameW = previewSize.height;
    final frameH = previewSize.width;
    final scale = (size.width / frameW) > (size.height / frameH)
        ? (size.width / frameW)
        : (size.height / frameH);
    final scaledW = frameW * scale;
    final scaledH = frameH * scale;
    final ox = (size.width - scaledW) / 2;
    final oy = (size.height - scaledH) / 2;

    final linePaint = Paint()
      ..color = Colors.green.withOpacity(0.7)
      ..strokeWidth = 2.0
      ..style = PaintingStyle.stroke;
    final dotPaint = Paint()
      ..color = Colors.green
      ..style = PaintingStyle.fill;
    final tipPaint = Paint()
      ..color = Colors.green
      ..style = PaintingStyle.fill;
    final whitePaint = Paint()..color = Colors.white;

    const perHand = 21;
    for (int h = 0; h + perHand <= handLandmarks.length; h += perHand) {
      final slice = handLandmarks.sublist(h, h + perHand);
      final pts = <Offset>[];
      for (final lm in slice) {
        final p = _rotate(lm.x, lm.y);
        double nx = p.dx, ny = p.dy;
        if (isFrontCamera) nx = 1.0 - nx;
        pts.add(Offset(nx * scaledW + ox, ny * scaledH + oy));
      }

      if (showFullHand) {
        for (final c in _connections) {
          canvas.drawLine(pts[c[0]], pts[c[1]], linePaint);
        }
        for (int i = 0; i < pts.length; i++) {
          final isTip =
              i == 0 || i == 4 || i == 8 || i == 12 || i == 16 || i == 20;
          canvas.drawCircle(
            pts[i],
            isTip ? 4.0 : 2.0,
            isTip ? tipPaint : dotPaint,
          );
          if (isTip) canvas.drawCircle(pts[i], 1.5, whitePaint);
        }
      } else {
        for (final idx in _minimalIndices) {
          canvas.drawCircle(pts[idx], 4.0, tipPaint);
          canvas.drawCircle(pts[idx], 1.5, whitePaint);
        }
      }
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => true;
}
