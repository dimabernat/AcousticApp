package com.droneacoustic.detector

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.Vibrator
import android.os.VibrationEffect
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.droneacoustic.detector.audio.*
import com.droneacoustic.detector.data.AudioEvidenceStore
import com.droneacoustic.detector.data.DroneEvent
import com.droneacoustic.detector.inference.DualAudioClassifier
import com.droneacoustic.detector.inference.ModelPrediction
import java.io.File
import java.io.ByteArrayOutputStream
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import android.media.MediaPlayer as AndroidMediaPlayer

class MainActivity : ComponentActivity() {
    private val handler = Handler(Looper.getMainLooper())
    private val inferenceExecutor = Executors.newSingleThreadExecutor()
    private val inferenceBusy = AtomicBoolean(false)
    @Volatile private var aiEngine: DualAudioClassifier? = null

    private var capture: MicrophoneCapture? = null
    private var monitoring by mutableStateOf(false)
    private var permissionGranted by mutableStateOf(false)
    private var rms by mutableStateOf(0f)
    private var peak by mutableStateOf(0f)
    private var dbfs by mutableStateOf(-120f)
    private var seconds by mutableStateOf(0f)
    private var status by mutableStateOf("Microphone stopped")
    private var spectrum by mutableStateOf(FloatArray(512))
    private var peakHz by mutableStateOf(0f)
    private var latestClip by mutableStateOf<File?>(null)
    private var feedbackStatus by mutableStateOf("No review submitted")
    private var aiStatus by mutableStateOf("Loading AI models…")
    private var ai1Prediction by mutableStateOf<ModelPrediction?>(null)
    private var ai2Prediction by mutableStateOf<ModelPrediction?>(null)
    private var detectedDrone by mutableStateOf(false)
    private var screenFlash by mutableStateOf(false)
    private var detectorSettings by mutableStateOf(DetectorSettings())
    private var showSettings by mutableStateOf(false)
    private var showRecordings by mutableStateOf(false)
    private var droneEvents by mutableStateOf<List<DroneEvent>>(emptyList())
    private var eventStatus by mutableStateOf("No drone event detected")
    private var belowLostThresholdSince = 0L
    private var eventCollecting = false
    private var eventPostRemaining = -1
    private val eventLock = Any()
    private val eventSamples = ByteArrayOutputStream(160_000)
    private var eventPeakHz = 0f
    private var resumeMonitoringAfterRecordings = false
    private var playbackPausedSearch = false

    // Evidence ring and classifier ring are separate: both retain the latest two seconds.
    private val ring = ArrayDeque<Short>(160_000)
    private val classifierRing = ArrayDeque<Short>(32_000)
    private var classifierSamplesSinceLastRun = 0
    private lateinit var store: AudioEvidenceStore
    private var player: AndroidMediaPlayer? = null

    private val permissionRequest = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        permissionGranted = granted
        if (granted) startCapture() else status = "Microphone permission denied"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        store = AudioEvidenceStore(this)
        detectorSettings = DetectorSettingsStore(this).load()
        droneEvents = store.listDroneEvents()
        permissionGranted = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        loadAiModels()
        setContent {
            MaterialTheme {
                Surface(Modifier.fillMaxSize(), color = Color(0xFF101820)) {
                    Dashboard(
                        monitoring, rms, peak, dbfs, seconds, status, spectrum, peakHz,
                        latestClip?.name, feedbackStatus, aiStatus, ai1Prediction, ai2Prediction,
                        detectedDrone, eventStatus, screenFlash, detectorSettings, showSettings, showRecordings, droneEvents,
                        { if (permissionGranted) startCapture() else permissionRequest.launch(Manifest.permission.RECORD_AUDIO) },
                        ::stopCapture, ::saveEvidence, ::playEvidence, ::shareEvidence, ::review,
                        { showSettings = true }, { showRecordings = true; droneEvents = store.listDroneEvents() },
                        ::saveSettings, { showSettings = false }, ::closeRecordings, ::playDroneEvent
                    )
                }
            }
        }
    }

    private fun loadAiModels() {
        inferenceExecutor.execute {
            try {
                val engine = DualAudioClassifier(applicationContext)
                aiEngine = engine
                handler.post { aiStatus = engine.status }
            } catch (e: Exception) {
                handler.post { aiStatus = "AI model loading failed: ${e.message ?: e.javaClass.simpleName}" }
            }
        }
    }

    private fun startCapture() {
        if (monitoring) return
        synchronized(classifierRing) {
            classifierRing.clear()
            classifierSamplesSinceLastRun = 0
        }
        ai1Prediction = null
        ai2Prediction = null
        status = "Starting microphone…"
        val engine = MicrophoneCapture(
            onMetrics = { m -> handler.post {
                rms = m.rms
                peak = m.peak
                dbfs = m.dbfs
                seconds = m.samplesCaptured.toFloat() / 16_000f
            } },
            onError = { e -> handler.post { status = e; monitoring = false } },
            onPcmFrame = ::processPcmFrame
        )
        capture = engine
        engine.start()
        monitoring = engine.isRunning()
        status = if (monitoring) "Listening — live spectrum and AI windows active" else "Microphone unavailable"
    }

    private fun processPcmFrame(frame: ShortArray) {
        synchronized(ring) {
            frame.forEach { ring.addLast(it); if (ring.size > 160_000) ring.removeFirst() }
        }
        var completedEvent: Pair<ShortArray, Float>? = null
        synchronized(eventLock) {
            if (eventCollecting) {
                frame.forEach { sample ->
                    if (eventPostRemaining != 0) {
                        eventSamples.write(sample.toInt() and 0xff)
                        eventSamples.write((sample.toInt() shr 8) and 0xff)
                        if (eventPostRemaining > 0) eventPostRemaining--
                    }
                }
                if (eventPostRemaining == 0) {
                    eventCollecting = false
                    completedEvent = pcmBytesToShorts(eventSamples.toByteArray()) to eventPeakHz
                    eventSamples.reset()
                }
            }
        }
        completedEvent?.let { event -> handler.post { persistDroneEvent(event.first, event.second) } }
        val completedWindow: FloatArray? = synchronized(classifierRing) {
            frame.forEach { classifierRing.addLast(it); if (classifierRing.size > 32_000) classifierRing.removeFirst() }
            classifierSamplesSinceLastRun += frame.size
            if (classifierRing.size == 32_000 && classifierSamplesSinceLastRun >= 8_000) {
                classifierSamplesSinceLastRun = 0
                val snapshot = classifierRing.toShortArray()
                FloatArray(snapshot.size) { index -> snapshot[index].toFloat() / 32_768f }
            } else null
        }

        if (completedWindow != null && inferenceBusy.compareAndSet(false, true)) {
            inferenceExecutor.execute {
                try {
                    val results = aiEngine?.classify(completedWindow)
                    handler.post {
                        if (results != null) {
                            ai1Prediction = results.getOrNull(0)
                            ai2Prediction = results.getOrNull(1)
                            val readyCount = results.count { it.ready }
                            aiStatus = if (readyCount == 2) "Both models analysing live audio" else aiEngine?.status ?: "AI unavailable"
                            updateDroneState(results)
                        } else {
                            aiStatus = "AI engine is not available yet"
                        }
                    }
                } catch (e: Exception) {
                    handler.post { aiStatus = "AI inference failed: ${e.message ?: e.javaClass.simpleName}" }
                } finally {
                    inferenceBusy.set(false)
                }
            }
        }

        val sp = SpectrumAnalyzer.analyze(frame)
        handler.post { spectrum = sp.magnitudes; peakHz = sp.peakHz }
    }

    private fun stopCapture() {
        capture?.stop()
        capture = null
        monitoring = false
        var partialEvent: Pair<ShortArray, Float>? = null
        synchronized(eventLock) {
            if (eventCollecting && eventSamples.size() > 0) partialEvent = pcmBytesToShorts(eventSamples.toByteArray()) to eventPeakHz
            eventSamples.reset()
            eventCollecting = false
            eventPostRemaining = -1
        }
        partialEvent?.let { persistDroneEvent(it.first, it.second) }
        detectedDrone = false
        belowLostThresholdSince = 0L
        status = "Microphone stopped"
    }

    private fun saveSettings(settings: DetectorSettings) {
        detectorSettings = settings.copy(
            lostThreshold = settings.lostThreshold.coerceAtMost(settings.foundThreshold)
        )
        DetectorSettingsStore(this).save(detectorSettings)
    }

    private fun droneScore(results: List<ModelPrediction>): Float? {
        val scores = results.filter { it.ready }.mapNotNull { prediction ->
            prediction.candidates.firstOrNull { it.first.equals("drone", ignoreCase = true) }?.second
        }
        return scores.maxOrNull()
    }

    private fun updateDroneState(results: List<ModelPrediction>) {
        if (!monitoring) return
        val score = droneScore(results) ?: return
        val now = System.currentTimeMillis()
        if (!detectedDrone && score >= detectorSettings.foundThreshold) {
            detectedDrone = true
            belowLostThresholdSince = 0L
            eventStatus = "DRONE FOUND · ${(score * 100).toInt()}% model score"
            beginDroneEvent()
            if (detectorSettings.vibrateOnFound) vibrate(longPulse = true)
            if (detectorSettings.flashOnFound) {
                screenFlash = true
                handler.postDelayed({ screenFlash = false }, 280)
            }
        } else if (detectedDrone) {
            if (score < detectorSettings.lostThreshold) {
                if (belowLostThresholdSince == 0L) belowLostThresholdSince = now
                val elapsed = (now - belowLostThresholdSince) / 1000L
                if (elapsed >= detectorSettings.lostDelaySeconds) {
                    detectedDrone = false
                    belowLostThresholdSince = 0L
                    eventStatus = "DRONE LOST"
                    if (detectorSettings.vibrateOnLost) vibrate(longPulse = false)
                    endDroneEvent()
                }
            } else {
                belowLostThresholdSince = 0L
                eventStatus = "DRONE DETECTED · ${(score * 100).toInt()}% model score"
            }
        }
    }

    private fun beginDroneEvent() {
        val preSamples = synchronized(ring) { ring.toShortArray() }
        val wanted = detectorSettings.preRollSeconds * 16_000
        synchronized(eventLock) {
            if (eventCollecting && eventPostRemaining >= 0) {
                // A new detection during the post-roll extends the same event instead of discarding it.
                eventPostRemaining = -1
            } else {
                eventSamples.reset()
                preSamples.takeLast(wanted).forEach { sample ->
                    eventSamples.write(sample.toInt() and 0xff)
                    eventSamples.write((sample.toInt() shr 8) and 0xff)
                }
                eventPeakHz = peakHz
                eventPostRemaining = -1
                eventCollecting = true
            }
        }
    }

    private fun endDroneEvent() {
        val postSamples = detectorSettings.postRollSeconds * 16_000
        var completed: Pair<ShortArray, Float>? = null
        synchronized(eventLock) {
            if (!eventCollecting) return
            if (postSamples <= 0) {
                eventCollecting = false
                completed = pcmBytesToShorts(eventSamples.toByteArray()) to eventPeakHz
                eventSamples.reset()
            } else {
                eventPostRemaining = postSamples
            }
        }
        completed?.let { persistDroneEvent(it.first, it.second) }
    }

    private fun pcmBytesToShorts(bytes: ByteArray): ShortArray = ShortArray(bytes.size / 2) { index ->
        val low = bytes[index * 2].toInt() and 0xff
        val high = bytes[index * 2 + 1].toInt() shl 8
        (low or high).toShort()
    }

    private fun persistDroneEvent(samples: ShortArray, detectedPeakHz: Float) {
        if (samples.isEmpty()) return
        val file = store.saveDroneEvent(samples, detectedPeakHz)
        latestClip = file
        droneEvents = store.listDroneEvents()
        eventStatus = "Saved drone event: ${file.name}"
    }

    private fun vibrate(longPulse: Boolean) {
        runCatching {
            val vibrator = getSystemService(Vibrator::class.java)
            if (vibrator?.hasVibrator() == true) {
                vibrator.vibrate(VibrationEffect.createOneShot(if (longPulse) 260L else 90L, if (longPulse) 190 else 90))
            }
        }
    }

    private fun playDroneEvent(event: DroneEvent) {
        if (!playbackPausedSearch) {
            resumeMonitoringAfterRecordings = monitoring
            playbackPausedSearch = true
            if (monitoring) stopCapture()
        }
        latestClip = event.file
        try {
            player?.release()
            player = AndroidMediaPlayer().apply {
                setDataSource(event.file.absolutePath)
                setOnCompletionListener { it.release(); player = null; feedbackStatus = "Playback finished" }
                prepare()
                start()
            }
            feedbackStatus = "Playing ${event.file.name} · ${String.format(Locale.US, "%.1f", event.peakHz)} Hz"
        } catch (e: Exception) { feedbackStatus = "Playback failed: ${e.message}" }
    }

    private fun closeRecordings() {
        showRecordings = false
        if (playbackPausedSearch) {
            playbackPausedSearch = false
            val shouldResume = resumeMonitoringAfterRecordings && detectorSettings.autoResumeAfterPlayback
            resumeMonitoringAfterRecordings = false
            if (shouldResume && permissionGranted) startCapture()
        }
    }

    private fun saveEvidence() {
        val samples = synchronized(ring) { ring.toShortArray().takeLast(32_000).toShortArray() }
        if (samples.isEmpty()) { feedbackStatus = "Start listening before saving evidence"; return }
        latestClip = store.saveClip(samples)
        feedbackStatus = "Saved ${latestClip?.name}"
    }

    private fun playEvidence() {
        val file = latestClip ?: return
        if (monitoring) stopCapture()
        try {
            player?.release()
            player = AndroidMediaPlayer().apply { setDataSource(file.absolutePath); prepare(); start() }
            feedbackStatus = "Playing saved audio · live search paused"
        } catch (e: Exception) { feedbackStatus = "Playback failed: ${e.message}" }
    }

    private fun shareEvidence() {
        val file = latestClip ?: return
        try {
            val uri = FileProvider.getUriForFile(this, "$packageName.files", file)
            val feedbackFile = store.feedbackFile()
            val uris = arrayListOf(uri)
            if (feedbackFile.exists()) uris.add(FileProvider.getUriForFile(this, "$packageName.files", feedbackFile))
            val intent = Intent(Intent.ACTION_SEND_MULTIPLE).apply {
                type = "*/*"
                putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(Intent.createChooser(intent, "Share audio and training feedback"))
        } catch (e: Exception) { feedbackStatus = "Share failed: ${e.message}" }
    }

    private fun review(isDrone: Boolean) {
        val file = latestClip ?: return
        store.appendFeedback(file, isDrone)
        feedbackStatus = if (isDrone) "Human feedback saved: DRONE" else "Human feedback saved: NOT DRONE"
    }

    override fun onStop() { stopCapture(); super.onStop() }
    override fun onDestroy() {
        stopCapture()
        player?.release()
        inferenceExecutor.shutdownNow()
        aiEngine?.close()
        aiEngine = null
        super.onDestroy()
    }
}

@Composable
private fun Dashboard(
    monitoring: Boolean, rms: Float, peak: Float, dbfs: Float, seconds: Float, status: String,
    spectrum: FloatArray, peakHz: Float, clipName: String?, feedback: String, aiStatus: String,
    ai1: ModelPrediction?, ai2: ModelPrediction?, detectedDrone: Boolean, eventStatus: String, screenFlash: Boolean,
    settings: DetectorSettings, showSettings: Boolean, showRecordings: Boolean, events: List<DroneEvent>,
    onStart: () -> Unit, onStop: () -> Unit, onSave: () -> Unit, onPlay: () -> Unit,
    onShare: () -> Unit, onReview: (Boolean) -> Unit, onOpenSettings: () -> Unit, onOpenRecordings: () -> Unit,
    onSaveSettings: (DetectorSettings) -> Unit, onCloseSettings: () -> Unit,
    onCloseRecordings: () -> Unit, onPlayEvent: (DroneEvent) -> Unit
) {
    Box(Modifier.fillMaxSize()) {
    LazyColumn(Modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        item {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("DRONE ACOUSTIC DETECTOR", color = Color.White, fontSize = 20.sp)
                    Text("Live acoustic analysis · dual AI", color = Color(0xFF9FB3C8), fontSize = 12.sp)
                }
                TextButton(onClick = onOpenSettings) { Text("SETTINGS") }
            }
        }
        item {
            Card(colors = CardDefaults.cardColors(containerColor = if (detectedDrone) Color(0xFF59352A) else Color(0xFF1B2A36))) {
                Column(Modifier.fillMaxWidth().padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(if (detectedDrone) "DRONE DETECTED" else "DRONE STATUS", color = if (detectedDrone) Color(0xFFFFC36B) else Color.White, fontSize = 16.sp)
                    Text(eventStatus, color = Color(0xFFB8C7D3), fontSize = 12.sp)
                }
            }
        }
        item { Button(onClick = onOpenRecordings, modifier = Modifier.fillMaxWidth()) { Text("DRONE RECORDINGS (${events.size})") } }
        item {
            Card(colors = CardDefaults.cardColors(containerColor = Color(0xFF1B2A36))) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("MICROPHONE", color = Color.White)
                        Spacer(Modifier.weight(1f))
                        Text(if (monitoring) "LIVE" else "STOPPED", color = if (monitoring) Color(0xFF59D98E) else Color.Yellow)
                    }
                    Text(status, color = Color.LightGray, fontSize = 12.sp)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(onClick = onStart, enabled = !monitoring, modifier = Modifier.weight(1f)) { Text("START") }
                        Button(onClick = onStop, enabled = monitoring, modifier = Modifier.weight(1f), colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF9B3D45))) { Text("STOP") }
                    }
                }
            }
        }
        item {
            Text("LIVE FREQUENCY SPECTRUM", color = Color.White)
            SpectrumView(spectrum, Modifier.fillMaxWidth().height(170.dp))
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("20 Hz", color = Color.LightGray, fontSize = 10.sp)
                Text("4 kHz", color = Color.LightGray, fontSize = 10.sp)
                Text("8 kHz", color = Color.LightGray, fontSize = 10.sp)
            }
            Text("Strongest FFT bin: ${String.format(Locale.US, "%.1f", peakHz)} Hz", color = Color(0xFF80DDAA))
        }
        item {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                SmallMetric("RMS", String.format(Locale.US, "%.4f", rms), Modifier.weight(1f))
                SmallMetric("PEAK", String.format(Locale.US, "%.4f", peak), Modifier.weight(1f))
                SmallMetric("dBFS", String.format(Locale.US, "%.1f", dbfs), Modifier.weight(1f))
            }
            Text("Captured: ${String.format(Locale.US, "%.1f", seconds)} sec", color = Color.LightGray, fontSize = 12.sp)
        }
        item {
            Card(colors = CardDefaults.cardColors(containerColor = Color(0xFF202F3A))) {
                Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("TWO-MODEL AI CLASSIFICATION", color = Color.White)
                    Text(aiStatus, color = Color(0xFF80DDAA), fontSize = 12.sp)
                    ModelResultCard("AI 1 · PRIMARY DETECTOR", ai1)
                    ModelResultCard("AI 2 · SECOND OPINION", ai2)
                    val firstReady = ai1?.takeIf { it.ready }
                    val secondReady = ai2?.takeIf { it.ready }
                    val bothReady = firstReady != null && secondReady != null
                    val disagreement = bothReady && firstReady!!.label != secondReady!!.label
                    if (bothReady) {
                        val firstLabel = firstReady!!.label
                        Text(
                            if (disagreement) "THE TWO MODELS DISAGREE" else "THE TWO MODELS AGREE ON: ${firstLabel.uppercase(Locale.US)}",
                            color = if (disagreement) Color(0xFFFFC36B) else Color(0xFF80DDAA), fontSize = 12.sp
                        )
                    } else {
                        Text("Waiting for both models and the first complete 2-second audio window.", color = Color.LightGray, fontSize = 11.sp)
                    }
                    Text("Scores are model softmax scores, not calibrated probabilities. A disagreement is shown rather than hidden.", color = Color.LightGray, fontSize = 10.sp)
                }
            }
        }
        item {
            Text("AUDIO EVIDENCE & HUMAN FEEDBACK", color = Color.White)
            Text("Save the most recent 2 seconds of microphone audio as a WAV clip.", color = Color.LightGray, fontSize = 12.sp)
            Button(onClick = onSave, enabled = monitoring, modifier = Modifier.fillMaxWidth()) { Text("SAVE LAST 2 SECONDS") }
            Text(clipName ?: "No audio clip saved yet", color = Color(0xFFB8C7D3), fontSize = 12.sp)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = onPlay, enabled = clipName != null, modifier = Modifier.weight(1f)) { Text("PLAY") }
                OutlinedButton(onClick = onShare, enabled = clipName != null, modifier = Modifier.weight(1f)) { Text("SHARE / EXPORT") }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = { onReview(true) }, enabled = clipName != null, modifier = Modifier.weight(1f), colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF28784E))) { Text("CONFIRM DRONE") }
                OutlinedButton(onClick = { onReview(false) }, enabled = clipName != null, modifier = Modifier.weight(1f)) { Text("NOT DRONE") }
            }
            Text(feedback, color = Color(0xFF9FB3C8), fontSize = 11.sp)
            Text("Saved files: Android/data/com.droneacoustic.detector/files/DroneAcoustic/evidence", color = Color.LightGray, fontSize = 10.sp)
        }
        item { Text("Input: 16 kHz · mono · PCM16 · FFT 1024 · AI window 2.0 sec / hop 0.5 sec", color = Color(0xFF78909C), fontSize = 10.sp) }
    }
    if (screenFlash) Box(Modifier.fillMaxSize().background(Color.White.copy(alpha = 0.78f)))
    if (showSettings) SettingsDialog(settings, onSaveSettings, onCloseSettings)
    if (showRecordings) RecordingsDialog(events, onPlayEvent, onCloseRecordings)
    }
}

@Composable
private fun SettingsDialog(settings: DetectorSettings, onSave: (DetectorSettings) -> Unit, onDismiss: () -> Unit) {
    var draft by remember(settings) { mutableStateOf(settings) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Detector settings") },
        text = {
            LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.heightIn(max = 560.dp)) {
                item { Text("Found threshold: ${(draft.foundThreshold * 100).toInt()}%") ; Slider(draft.foundThreshold, { v -> draft = draft.copy(foundThreshold = v, lostThreshold = draft.lostThreshold.coerceAtMost(v)) }, valueRange = 0.05f..1f) }
                item { Text("Lost threshold: ${(draft.lostThreshold * 100).toInt()}%") ; Slider(draft.lostThreshold, { v -> draft = draft.copy(lostThreshold = v.coerceAtMost(draft.foundThreshold)) }, valueRange = 0.05f..1f) }
                item { Text("Lost confirmation delay: ${draft.lostDelaySeconds} sec") ; Slider(draft.lostDelaySeconds.toFloat(), { draft = draft.copy(lostDelaySeconds = it.toInt()) }, valueRange = 1f..20f, steps = 18) }
                item { Text("Pre-event recording: ${draft.preRollSeconds} sec") ; Slider(draft.preRollSeconds.toFloat(), { draft = draft.copy(preRollSeconds = it.toInt()) }, valueRange = 0f..10f, steps = 9) }
                item { Text("Post-event recording: ${draft.postRollSeconds} sec") ; Slider(draft.postRollSeconds.toFloat(), { draft = draft.copy(postRollSeconds = it.toInt()) }, valueRange = 0f..10f, steps = 9) }
                item { SettingSwitch("Vibrate when drone is found", draft.vibrateOnFound) { draft = draft.copy(vibrateOnFound = it) } }
                item { SettingSwitch("Vibrate when drone is lost", draft.vibrateOnLost) { draft = draft.copy(vibrateOnLost = it) } }
                item { SettingSwitch("Flash screen when drone is found", draft.flashOnFound) { draft = draft.copy(flashOnFound = it) } }
                item { SettingSwitch("Resume search after leaving recordings", draft.autoResumeAfterPlayback) { draft = draft.copy(autoResumeAfterPlayback = it) } }
            }
        },
        confirmButton = { TextButton(onClick = { onSave(draft); onDismiss() }) { Text("SAVE") } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("CANCEL") } }
    )
}

@Composable
private fun SettingSwitch(label: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text(label, Modifier.weight(1f), fontSize = 13.sp)
        Switch(checked, onChange)
    }
}

@Composable
private fun RecordingsDialog(events: List<DroneEvent>, onPlay: (DroneEvent) -> Unit, onClose: () -> Unit) {
    AlertDialog(
        onDismissRequest = onClose,
        title = { Text("Detected drone recordings") },
        text = {
            if (events.isEmpty()) Text("No automatic drone recordings yet.") else LazyColumn(Modifier.heightIn(max = 520.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                items(events.size) { index ->
                    val event = events[index]
                    Card {
                        Row(Modifier.fillMaxWidth().padding(10.dp), verticalAlignment = Alignment.CenterVertically) {
                            Column(Modifier.weight(1f)) {
                                Text(event.timestamp, fontSize = 12.sp)
                                Text("Peak frequency: ${String.format(Locale.US, "%.1f", event.peakHz)} Hz", fontSize = 12.sp)
                                Text(event.file.name, fontSize = 9.sp, color = Color.Gray)
                            }
                            TextButton(onClick = { onPlay(event) }) { Text("PLAY") }
                        }
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = onClose) { Text("BACK") } }
    )
}

@Composable
private fun ModelResultCard(title: String, prediction: ModelPrediction?) {
    Column(Modifier.fillMaxWidth().background(Color(0xFF17232C), RoundedCornerShape(8.dp)).padding(10.dp), verticalArrangement = Arrangement.spacedBy(3.dp)) {
        Text(title, color = Color(0xFF9FB3C8), fontSize = 10.sp)
        if (prediction == null) {
            Text("Waiting for model…", color = Color.LightGray, fontSize = 13.sp)
        } else if (!prediction.ready) {
            Text(prediction.label, color = Color(0xFFFFC36B), fontSize = 13.sp)
            prediction.error?.let { Text(it, color = Color.LightGray, fontSize = 10.sp) }
        } else {
            Text("${prediction.label.uppercase(Locale.US)}  ·  ${(prediction.score * 100f).toInt()}% score", color = Color.White, fontSize = 15.sp)
            val alternatives = prediction.candidates.drop(1).take(2).joinToString("   ") { "${it.first}: ${(it.second * 100f).toInt()}%" }
            if (alternatives.isNotBlank()) Text("Also considered: $alternatives", color = Color.LightGray, fontSize = 10.sp)
        }
    }
}

@Composable
private fun SpectrumView(values: FloatArray, modifier: Modifier = Modifier) {
    Canvas(modifier.background(Color(0xFF0A1118), RoundedCornerShape(12.dp)).padding(8.dp)) {
        val n = minOf(values.size, 256)
        if (n < 2) return@Canvas
        val maxValue = values.maxOrNull()?.coerceAtLeast(1e-7f) ?: 1f
        for (g in 1..3) {
            val y = size.height * g / 4
            drawLine(Color(0xFF263746), Offset(0f, y), Offset(size.width, y), 1f)
        }
        val path = Path()
        for (i in 0 until n) {
            val x = size.width * i / (n - 1)
            val magnitude = (values[i] / maxValue).coerceIn(0f, 1f)
            val y = size.height * (1f - magnitude)
            if (i == 0) path.moveTo(x, y) else path.lineTo(x, y)
        }
        drawPath(path, Color(0xFF59D98E), style = androidx.compose.ui.graphics.drawscope.Stroke(width = 2.dp.toPx(), cap = StrokeCap.Round))
    }
}

@Composable
private fun SmallMetric(label: String, value: String, modifier: Modifier) {
    Card(modifier = modifier, colors = CardDefaults.cardColors(containerColor = Color(0xFF1B2A36))) {
        Column(Modifier.padding(10.dp)) {
            Text(label, color = Color.LightGray, fontSize = 10.sp)
            Text(value, color = Color.White, fontSize = 17.sp)
        }
    }
}
