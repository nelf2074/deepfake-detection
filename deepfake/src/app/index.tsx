import { useState, useEffect } from 'react';
import { StyleSheet, Text, View, TouchableOpacity, ActivityIndicator, ScrollView, Image } from 'react-native';
import * as DocumentPicker from 'expo-document-picker';
import axios from 'axios';

export default function App() {
  const [videoFile, setVideoFile] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [result, setResult] = useState<any>(null);

  // State untuk visualisasi loading AI
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisProgress, setAnalysisProgress] = useState(0);
  const [estimatedTimeLeft, setEstimatedTimeLeft] = useState(60); // Estimasi 60 detik karena Grad-CAM berat

  // Efek untuk menjalankan bar progres simulasi saat AI menganalisis
  useEffect(() => {
    let interval: NodeJS.Timeout;
    if (isAnalyzing) {
      interval = setInterval(() => {
        setAnalysisProgress((prev) => {
          if (prev < 70) return prev + 2; // Cepat di awal
          if (prev < 90) return prev + 1; // Melambat di tengah
          if (prev < 99) return prev + 0.5; // Sangat lambat di akhir agar tidak cepat mentok 99%
          return 99;
        });
        setEstimatedTimeLeft((prev) => (prev > 1 ? prev - 1 : 0));
      }, 1000); // Update tiap 1 detik
    }
    return () => clearInterval(interval);
  }, [isAnalyzing]);

  // Fungsi untuk membuka galeri/file explorer
  const pickVideo = async () => {
    try {
      const result = await DocumentPicker.getDocumentAsync({
        type: 'video/mp4', // Hanya izinkan video mp4
        copyToCacheDirectory: true,
      });

      if (!result.canceled && result.assets && result.assets.length > 0) {
        setVideoFile(result.assets[0]);
        setResult(null); // Reset hasil jika ganti video
      }
    } catch (err) {
      console.log('Error picking video:', err);
    }
  };

  // Fungsi untuk mengirim video ke Backend
  const handleUpload = async () => {
    if (!videoFile) {
      alert('Tolong pilih video terlebih dahulu!');
      return;
    }

    setLoading(true);
    setUploadProgress(0);
    setIsAnalyzing(false);
    setAnalysisProgress(0);
    setEstimatedTimeLeft(60);

    // Siapkan wadah pengiriman data
    const formData = new FormData();

    // Format khusus: Bedakan pengiriman via Web Browser dan via HP asli
    if (videoFile.file) {
      // Mode Web (Browser)
      formData.append('video', videoFile.file);
    } else {
      // Mode Mobile (Android/iOS)
      formData.append('video', {
        uri: videoFile.uri,
        name: videoFile.name || 'video.mp4',
        type: videoFile.mimeType || 'video/mp4',
      } as any);
    }

    try {
      // Mengambil URL API dari file .env (Jika tidak ada, fallback ke localhost)
      const API_URL = process.env.EXPO_PUBLIC_API_URL || 'http://127.0.0.1:8000';
      const response = await axios.post(`${API_URL}/predict`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
        onUploadProgress: (progressEvent) => {
          if (progressEvent.total) {
            const percentCompleted = Math.round((progressEvent.loaded * 100) / progressEvent.total);
            setUploadProgress(percentCompleted);
            if (percentCompleted >= 100) {
              setIsAnalyzing(true);
            }
          }
        },
      });

      setResult(response.data);
    } catch (error) {
      console.error(error);
      alert('Gagal menghubungi server! Pastikan API FastAPI sudah berjalan.');
    } finally {
      setLoading(false);
      setIsAnalyzing(false);
    }
  };

  return (
    <ScrollView style={styles.mainContainer} contentContainerStyle={styles.scrollContainer}>
      <View style={styles.container}>
        <Text style={styles.title}>Deteksi Deepfake</Text>
        <Text style={styles.subtitle}>Xception-LSTM Model</Text>

        {/* Area Status Video yang Dipilih */}
        <View style={styles.uploadBox}>
          {videoFile ? (
            <Text style={{ color: 'green', textAlign: 'center' }}>
              Video Terpilih: {videoFile.name}
            </Text>
          ) : (
            <Text style={{ color: 'gray', textAlign: 'center' }}>
              Belum ada video yang dipilih
            </Text>
          )}
        </View>

        {/* Tombol Pilih Video */}
        <TouchableOpacity style={styles.buttonSecondary} onPress={pickVideo}>
          <Text style={styles.buttonTextSecondary}>Pilih Video .mp4</Text>
        </TouchableOpacity>

        {/* VISUALISASI PROGRESS BAR */}
        {loading && (
          <View style={styles.progressContainer}>
            <View style={styles.progressBarBackground}>
              <View 
                style={[
                  styles.progressBarFill, 
                  { width: `${!isAnalyzing ? uploadProgress : Math.floor(analysisProgress)}%` }
                ]} 
              />
            </View>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', marginTop: 8 }}>
              <Text style={styles.progressText}>
                {!isAnalyzing ? 'Mengunggah Video...' : 'Menganalisis AI & Grad-CAM...'}
              </Text>
              <Text style={styles.progressText}>
                {!isAnalyzing ? `${uploadProgress}%` : `${Math.floor(analysisProgress)}%`}
              </Text>
            </View>
            {isAnalyzing && (
              <Text style={styles.progressSubtext}>
                Estimasi waktu tersisa: ~{estimatedTimeLeft} detik
              </Text>
            )}
          </View>
        )}

        {/* Tombol Mulai Deteksi */}
        <TouchableOpacity 
          style={[styles.buttonPrimary, (!videoFile || loading) && styles.buttonDisabled]} 
          onPress={handleUpload}
          disabled={!videoFile || loading}
        >
          {loading ? (
             <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'center' }}>
               <ActivityIndicator color="white" style={{ marginRight: 10 }} />
               <Text style={styles.buttonTextPrimary}>Memproses...</Text>
             </View>
          ) : (
            <Text style={styles.buttonTextPrimary}>Mulai Deteksi AI</Text>
          )}
        </TouchableOpacity>

        {/* Menampilkan Hasil */}
        {result && (
          <View style={styles.resultBox}>
            {result.status === 'error' ? (
              <>
                <Text style={[styles.resultTitle, { color: 'red' }]}>Terjadi Kesalahan:</Text>
                <Text style={{ color: 'red', marginTop: 10, textAlign: 'center' }}>
                  {result.message}
                </Text>
              </>
            ) : (
              <>
                <Text style={styles.resultTitle}>Hasil Prediksi:</Text>
                <Text style={[styles.resultLabel, { color: result.prediction === 'FAKE' ? '#e74c3c' : '#2ecc71' }]}>
                  {result.prediction}
                </Text>
                <View style={{ flexDirection: 'row', justifyContent: 'space-around', width: '100%', marginTop: 5 }}>
                  <View style={{ alignItems: 'center', paddingHorizontal: 10 }}>
                    <Text style={{ fontSize: 12, color: '#64748b', marginBottom: 4 }}>Probabilitas FAKE</Text>
                    <Text style={[styles.resultText, { color: '#e74c3c' }]}>
                      {(result.raw_probability * 100).toFixed(2)}%
                    </Text>
                  </View>
                  <View style={{ width: 1, backgroundColor: '#cbd5e1' }} />
                  <View style={{ alignItems: 'center', paddingHorizontal: 10 }}>
                    <Text style={{ fontSize: 12, color: '#64748b', marginBottom: 4 }}>Tingkat Keyakinan</Text>
                    <Text style={[styles.resultText, { color: '#0284c7' }]}>
                      {(result.confidence * 100).toFixed(2)}%
                    </Text>
                  </View>
                </View>
              </>
            )}
          </View>
        )}

        {/* Menampilkan Frame Wajah Terdeteksi */}
        {result && result.status !== 'error' && result.frames && result.frames.length > 0 && (
          <View style={styles.framesContainer}>
            <Text style={styles.framesTitle}>Wajah Terdeteksi ({result.frames.length} Frame)</Text>
            <Text style={styles.framesSubtitle}>Urutan frame wajah yang diumpankan ke model CNN-LSTM</Text>
            <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.framesScrollView}>
              {result.frames.map((base64Str: string, index: number) => (
                <View key={`raw-${index}`} style={styles.frameWrapper}>
                  <Image
                    source={{ uri: `data:image/jpeg;base64,${base64Str}` }}
                    style={styles.frameImage}
                  />
                  <Text style={styles.frameLabel}>F-{index + 1}</Text>
                </View>
              ))}
            </ScrollView>

            {/* Menampilkan Grad-CAM Heatmap jika ada */}
            {result.gradcam_frames && result.gradcam_frames.length > 0 && (
              <>
                <View style={{ height: 1, backgroundColor: '#e2e8f0', marginVertical: 15 }} />
                <Text style={styles.framesTitle}>Sinar-X AI (Grad-CAM)</Text>
                <Text style={styles.framesSubtitle}>Area merah menunjukkan titik manipulasi yang dicurigai model</Text>
                <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.framesScrollView}>
                  {result.gradcam_frames.map((base64Str: string, index: number) => (
                    <View key={`cam-${index}`} style={styles.frameWrapper}>
                      <Image
                        source={{ uri: `data:image/jpeg;base64,${base64Str}` }}
                        style={styles.frameImage}
                      />
                      <Text style={styles.frameLabel}>Heatmap {index + 1}</Text>
                    </View>
                  ))}
                </ScrollView>
              </>
            )}

            {/* Menampilkan Metrik Grad-CAM jika ada */}
            {result.gradcam_metrics && (
              <View style={styles.metricsContainer}>
                <Text style={styles.framesTitle}>Metrik Kuantitatif Grad-CAM</Text>
                <Text style={styles.framesSubtitle}>Analisis matematis dari peta panas AI</Text>

                <View style={styles.metricsGrid}>
                  <View style={styles.metricBox}>
                    <Text style={styles.metricValue}>{result.gradcam_metrics.avg_attention_coverage.toFixed(1)}%</Text>
                    <Text style={styles.metricLabel}>Attention Coverage</Text>
                  </View>
                  <View style={styles.metricBox}>
                    <Text style={styles.metricValue}>{result.gradcam_metrics.avg_fra.toFixed(1)}%</Text>
                    <Text style={styles.metricLabel}>False Region (FRA)</Text>
                  </View>
                  <View style={styles.metricBox}>
                    <Text style={styles.metricValue}>{result.gradcam_metrics.avg_activation_intensity.toFixed(2)}</Text>
                    <Text style={styles.metricLabel}>Avg. Intensity</Text>
                  </View>
                  <View style={styles.metricBox}>
                    <Text style={styles.metricValue}>{result.gradcam_metrics.mdr.toFixed(1)}%</Text>
                    <Text style={styles.metricLabel}>Detection Rate</Text>
                  </View>
                </View>
              </View>
            )}
          </View>
        )}
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  mainContainer: {
    flex: 1,
    backgroundColor: '#f5f5f5',
  },
  scrollContainer: {
    flexGrow: 1,
  },
  container: {
    alignItems: 'center',
    padding: 20,
    paddingTop: 40,
    paddingBottom: 40,
    width: '100%',
    maxWidth: 600,
    alignSelf: 'center',
  },
  title: {
    fontSize: 28,
    fontWeight: 'bold',
    marginBottom: 5,
    color: '#1e293b',
  },
  subtitle: {
    fontSize: 16,
    color: '#64748b',
    marginBottom: 40,
  },
  uploadBox: {
    width: '100%',
    padding: 20,
    borderWidth: 2,
    borderColor: '#cbd5e1',
    borderStyle: 'dashed',
    borderRadius: 10,
    marginBottom: 20,
    backgroundColor: '#fff',
  },
  buttonPrimary: {
    backgroundColor: '#0284c7',
    padding: 15,
    borderRadius: 10,
    width: '100%',
    alignItems: 'center',
  },
  buttonSecondary: {
    backgroundColor: 'white',
    borderWidth: 1,
    borderColor: '#0284c7',
    padding: 15,
    borderRadius: 10,
    width: '100%',
    alignItems: 'center',
    marginBottom: 15,
  },
  buttonDisabled: {
    backgroundColor: '#bae6fd',
  },
  buttonTextPrimary: {
    color: 'white',
    fontSize: 16,
    fontWeight: 'bold',
  },
  buttonTextSecondary: {
    color: '#0284c7',
    fontSize: 16,
    fontWeight: 'bold',
  },
  progressContainer: {
    width: '100%',
    backgroundColor: 'white',
    padding: 15,
    borderRadius: 10,
    marginBottom: 15,
    borderWidth: 1,
    borderColor: '#e2e8f0',
  },
  progressBarBackground: {
    height: 12,
    backgroundColor: '#f1f5f9',
    borderRadius: 6,
    overflow: 'hidden',
  },
  progressBarFill: {
    height: '100%',
    backgroundColor: '#0284c7',
    borderRadius: 6,
  },
  progressText: {
    fontSize: 14,
    color: '#334155',
    fontWeight: 'bold',
  },
  progressSubtext: {
    fontSize: 12,
    color: '#64748b',
    marginTop: 5,
    textAlign: 'center',
  },
  resultBox: {
    marginTop: 30,
    padding: 20,
    backgroundColor: 'white',
    borderRadius: 10,
    width: '100%',
    alignItems: 'center',
    shadowColor: '#000',
    shadowOpacity: 0.05,
    shadowRadius: 10,
    elevation: 3,
    borderWidth: 1,
    borderColor: '#e2e8f0',
  },
  resultTitle: {
    fontSize: 18,
    color: '#64748b',
  },
  resultLabel: {
    fontSize: 32,
    fontWeight: 'bold',
    marginVertical: 10,
  },
  resultText: {
    fontSize: 16,
    fontWeight: 'bold',
    color: '#1e293b',
  },
  framesContainer: {
    marginTop: 25,
    width: '100%',
    backgroundColor: 'white',
    borderRadius: 10,
    padding: 15,
    shadowColor: '#000',
    shadowOpacity: 0.05,
    shadowRadius: 10,
    elevation: 3,
    borderWidth: 1,
    borderColor: '#e2e8f0',
  },
  framesTitle: {
    fontSize: 16,
    fontWeight: 'bold',
    color: '#1e293b',
    marginBottom: 2,
  },
  framesSubtitle: {
    fontSize: 12,
    color: '#64748b',
    marginBottom: 15,
  },
  framesScrollView: {
    paddingVertical: 5,
    flexDirection: 'row',
  },
  frameWrapper: {
    alignItems: 'center',
    width: 80,
    marginRight: 12,
  },
  frameImage: {
    width: 80,
    height: 80,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: '#e2e8f0',
    backgroundColor: '#f8fafc',
  },
  frameLabel: {
    fontSize: 10,
    color: '#64748b',
    fontWeight: 'bold',
    marginTop: 6,
  },
  metricsContainer: {
    marginTop: 20,
    paddingTop: 20,
    borderTopWidth: 1,
    borderTopColor: '#e2e8f0',
  },
  metricsGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'space-between',
    marginTop: 10,
  },
  metricBox: {
    width: '48%',
    backgroundColor: '#f8fafc',
    padding: 12,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: '#e2e8f0',
    marginBottom: 10,
    alignItems: 'center',
  },
  metricValue: {
    fontSize: 18,
    fontWeight: 'bold',
    color: '#0284c7',
    marginBottom: 4,
  },
  metricLabel: {
    fontSize: 11,
    color: '#64748b',
    textAlign: 'center',
  },
});
