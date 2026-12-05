package com.droneacoustic.detector.audio

import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Process
import kotlin.concurrent.thread

/**
 * Foreground-activity microphone capture for Stage 2.
 * Samples are PCM16, mono, 16 kHz. No classification is claimed at this stage.
 */
class MicrophoneCapture(
    private val onMetrics: (AudioMetrics) -> Unit,
    private val onError: (String) -> Unit,
    private val onPcmFrame: (ShortArray) -> Unit = {}
) {
    companion object {
        const val SAMPLE_RATE = 16_000
        private const val FRAME_SAMPLES = 1_600 // 100 ms; allows an exact 0.5-second classifier hop
    }

    @Volatile private var running = false
    private var audioRecord: AudioRecord? = null
    private var worker: Thread? = null
    @Volatile private var sampleCount = 0L

    @Synchronized
    fun start() {
        if (running) return
        val minBytes = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        if (minBytes <= 0) {
            onError("This device did not provide a supported 16 kHz mono recording configuration (code $minBytes).")
            return
        }
        val bufferBytes = maxOf(minBytes * 2, FRAME_SAMPLES * 2 * 2)
        try {
            val recorder = AudioRecord(
                MediaRecorder.AudioSource.MIC,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                bufferBytes
            )
            if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                recorder.release()
                onError("Android could not initialize the microphone. Check microphone access and device availability.")
                return
            }
            audioRecord = recorder
            sampleCount = 0L
            recorder.startRecording()
            running = true
            worker = thread(name = "DroneAudioCapture", isDaemon = true) {
                Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO)
                val frame = ShortArray(FRAME_SAMPLES)
                while (running) {
                    val read = try {
                        recorder.read(frame, 0, frame.size, AudioRecord.READ_BLOCKING)
                    } catch (e: Exception) {
                        if (running) onError("Microphone read failed: ${e.message ?: e.javaClass.simpleName}")
                        break
                    }
                    if (read > 0) {
                        sampleCount += read
                        onMetrics(AudioMath.measure(frame, read, sampleCount))
                        onPcmFrame(frame.copyOf(read))
                    } else if (read < 0 && running) {
                        onError("Microphone read error (AudioRecord code $read).")
                        break
                    }
                }
                running = false
            }
        } catch (e: SecurityException) {
            try { audioRecord?.release() } catch (_: Exception) {}
            audioRecord = null
            onError("Microphone permission was not granted.")
        } catch (e: Exception) {
            try { audioRecord?.release() } catch (_: Exception) {}
            audioRecord = null
            running = false
            onError("Could not start microphone: ${e.message ?: e.javaClass.simpleName}")
        }
    }

    @Synchronized
    fun stop() {
        running = false
        try { audioRecord?.let { if (it.recordingState == AudioRecord.RECORDSTATE_RECORDING) it.stop() } } catch (_: Exception) {}
        try { worker?.join(1_000) } catch (_: InterruptedException) { Thread.currentThread().interrupt() }
        try { audioRecord?.release() } catch (_: Exception) {}
        audioRecord = null
        worker = null
    }

    fun isRunning(): Boolean = running
}
