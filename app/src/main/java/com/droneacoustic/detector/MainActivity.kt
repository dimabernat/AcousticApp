package com.droneacoustic.detector

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import com.droneacoustic.detector.audio.AudioMetrics
import com.droneacoustic.detector.audio.MicrophoneCapture
import java.util.Locale

class MainActivity : ComponentActivity() {
    private val mainHandler = Handler(Looper.getMainLooper())
    private var capture: MicrophoneCapture? = null
    private var monitoring by mutableStateOf(false)
    private var permissionGranted by mutableStateOf(false)
    private var rms by mutableStateOf(0f)
    private var peak by mutableStateOf(0f)
    private var dbfs by mutableStateOf(-120f)
    private var capturedSeconds by mutableStateOf(0f)
    private var status by mutableStateOf("Microphone stopped")
    private var errorMessage by mutableStateOf<String?>(null)

    private val permissionRequest = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        permissionGranted = granted
        if (granted) startCapture() else {
            status = "Microphone permission denied"
            errorMessage = "Allow microphone access in Android Settings to start monitoring."
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        permissionGranted = ContextCompat.checkSelfPermission(
            this, Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED

        setContent {
            MaterialTheme {
                Surface(modifier = Modifier.fillMaxSize(), color = Color(0xFF101820)) {
                    Dashboard(
                        monitoring = monitoring,
                        permissionGranted = permissionGranted,
                        rms = rms,
                        peak = peak,
                        dbfs = dbfs,
                        capturedSeconds = capturedSeconds,
                        status = status,
                        errorMessage = errorMessage,
                        onStart = {
                            errorMessage = null
                            if (permissionGranted) startCapture()
                            else permissionRequest.launch(Manifest.permission.RECORD_AUDIO)
                        },
                        onStop = { stopCapture() }
                    )
                }
            }
        }
    }

    private fun startCapture() {
        if (monitoring) return
        errorMessage = null
        status = "Starting microphone…"
        val engine = MicrophoneCapture(
            onMetrics = { metrics -> mainHandler.post { updateMetrics(metrics) } },
            onError = { message -> mainHandler.post {
                errorMessage = message
                status = "Microphone error"
                monitoring = false
            } }
        )
        capture = engine
        engine.start()
        if (engine.isRunning()) {
            monitoring = true
            status = "Listening — audio level monitoring"
        }
    }

    private fun updateMetrics(metrics: AudioMetrics) {
        rms = metrics.rms
        peak = metrics.peak
        dbfs = metrics.dbfs
        capturedSeconds = metrics.samplesCaptured.toFloat() / MicrophoneCapture.SAMPLE_RATE
    }

    private fun stopCapture() {
        capture?.stop()
        capture = null
        monitoring = false
        status = "Microphone stopped"
    }

    override fun onStop() {
        // Stage 2 deliberately stops capture when the app leaves the foreground.
        // Background listening will be added with a correctly declared microphone foreground service.
        stopCapture()
        super.onStop()
    }

    override fun onDestroy() {
        stopCapture()
        super.onDestroy()
    }
}

@Composable
private fun Dashboard(
    monitoring: Boolean,
    permissionGranted: Boolean,
    rms: Float,
    peak: Float,
    dbfs: Float,
    capturedSeconds: Float,
    status: String,
    errorMessage: String?,
    onStart: () -> Unit,
    onStop: () -> Unit
) {
    Column(
        modifier = Modifier.fillMaxSize().padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        Text("DRONE ACOUSTIC DETECTOR", color = Color.White, fontSize = 20.sp)
        Text("Android foundation • Stage 2", color = Color(0xFF9FB3C8), fontSize = 13.sp)

        Card(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(18.dp),
            colors = CardDefaults.cardColors(containerColor = Color(0xFF1B2A36))
        ) {
            Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("MICROPHONE", color = Color.White, fontSize = 14.sp)
                    Spacer(Modifier.weight(1f))
                    Text(if (monitoring) "LIVE" else "STOPPED",
                        color = if (monitoring) Color(0xFF59D98E) else Color(0xFFFFC857))
                }
                Text(status, color = Color(0xFFB8C7D3), fontSize = 13.sp)
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    if (!monitoring) Button(onClick = onStart, modifier = Modifier.weight(1f)) {
                        Text(if (permissionGranted) "START LISTENING" else "ALLOW & START")
                    } else Button(onClick = onStop, modifier = Modifier.weight(1f)) {
                        Text("STOP")
                    }
                }
            }
        }

        Text("LIVE AUDIO LEVELS", color = Color.White, fontSize = 15.sp)
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            MetricCard("RMS", String.format(Locale.US, "%.4f", rms), Modifier.weight(1f))
            MetricCard("PEAK", String.format(Locale.US, "%.4f", peak), Modifier.weight(1f))
        }
        MetricCard("LEVEL", String.format(Locale.US, "%.1f dBFS", dbfs), Modifier.fillMaxWidth())
        MetricCard("CAPTURED", String.format(Locale.US, "%.1f seconds", capturedSeconds), Modifier.fillMaxWidth())

        if (errorMessage != null) {
            Card(colors = CardDefaults.cardColors(containerColor = Color(0xFF48272B))) {
                Text(errorMessage, color = Color.White, modifier = Modifier.padding(14.dp))
            }
        }

        Spacer(Modifier.height(2.dp))
        Text("AI CLASSIFICATION: NOT CONNECTED", color = Color(0xFFFFC857), fontSize = 14.sp)
        Text(
            "The original PyTorch model file was not included in the recovered desktop archive. " +
                "This build captures and measures microphone audio; it does not invent drone predictions.",
            color = Color(0xFFB8C7D3), fontSize = 12.sp
        )
        Spacer(Modifier.weight(1f))
        Text("Input format: 16 kHz • mono • PCM 16-bit • 200 ms frames",
            color = Color(0xFF78909C), fontSize = 11.sp)
    }
}

@Composable
private fun MetricCard(title: String, value: String, modifier: Modifier = Modifier) {
    Card(
        modifier = modifier,
        shape = RoundedCornerShape(14.dp),
        colors = CardDefaults.cardColors(containerColor = Color(0xFF1B2A36))
    ) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
            Text(title, color = Color(0xFF9FB3C8), fontSize = 11.sp)
            Text(value, color = Color.White, fontSize = 21.sp)
        }
    }
}
