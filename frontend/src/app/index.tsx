import { useEffect, useState } from 'react';
import {
  ActivityIndicator,
  Image,
  LayoutChangeEvent,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  useWindowDimensions,
  View,
} from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import * as DocumentPicker from 'expo-document-picker';
import axios from 'axios';

// ---------------------------------------------------------------------------
// Warna dan ukuran dasar (satu sumber agar tampilan konsisten di semua platform)
// ---------------------------------------------------------------------------
const C = {
  bg: '#F5F6FB',
  card: '#FFFFFF',
  border: '#E7E9F3',
  text: '#1E1B4B',
  muted: '#6B7091',
  primary: '#4F46E5',
  primarySoft: '#EEF0FF',
  fake: '#E11D48',
  fakeSoft: '#FFF1F3',
  real: '#0D9488',
  realSoft: '#EFFCF9',
  warnSoft: '#FFF8EB',
  warnBorder: '#FDE3B0',
  warnText: '#8A5A12',
};
const BREAKPOINT_WIDE = 760; // >= 760 px: dua kolom (tablet dan web)

// Kategori kekuatan bukti mengikuti skala verbal AFSP (Bab II 2.2.7.4), dibatasi sampai "kuat";
// LR di atas 10.000 (atau di bawah 0,0001) tetap dikategorikan "kuat" dan angkanya dipotong.
const BATAS_TAMPIL_LR = 10000;
const KATEGORI = ['Lemah', 'Sedang', 'Cukup kuat', 'Kuat'];
const RENTANG = ['1–10', '10–100', '100–1.000', '≥ 1.000'];

const persen = (x: number) => `${(x * 100).toFixed(2).replace('.', ',')}%`;
const angka = (x: number, d = 1) => x.toFixed(d).replace('.', ',');

// Format angka Indonesia: titik pemisah ribuan, koma desimal
function ribuan(x: number, d: number) {
  const [bulat, pecahan] = x.toFixed(d).split('.');
  const bulatTitik = bulat.replace(/\B(?=(\d{3})+(?!\d))/g, '.');
  return pecahan ? `${bulatTitik},${pecahan}` : bulatTitik;
}

function formatLR(lr: number) {
  if (lr >= BATAS_TAMPIL_LR) return '> 10.000';
  if (lr <= 1 / BATAS_TAMPIL_LR) return '< 0,0001';
  return lr >= 1 ? ribuan(lr, 2) : lr.toPrecision(3).replace('.', ',');
}

function indeksKategori(lr: number) {
  const kekuatan = lr >= 1 ? lr : 1 / lr;
  return kekuatan >= 1000 ? 3 : kekuatan >= 100 ? 2 : kekuatan >= 10 ? 1 : 0;
}

function artiLR(lr: number) {
  const kekuatan = lr >= 1 ? lr : 1 / lr;
  const kali = kekuatan >= BATAS_TAMPIL_LR
    ? 'lebih dari 10.000'
    : ribuan(kekuatan, kekuatan >= 100 ? 0 : kekuatan >= 10 ? 1 : 2);
  return lr >= 1
    ? `${kali}x lebih mendukung PALSU`
    : `${kali}x lebih mendukung ASLI`;
}

function ukuranBerkas(bytes?: number) {
  if (!bytes) return '';
  return bytes > 1024 * 1024 ? `${angka(bytes / 1024 / 1024)} MB` : `${Math.round(bytes / 1024)} KB`;
}

// ---------------------------------------------------------------------------
// Komponen kecil
// ---------------------------------------------------------------------------
function Card({ children, style }: { children: React.ReactNode; style?: any }) {
  return <View style={[styles.card, style]}>{children}</View>;
}

function SectionTitle({ title, subtitle }: { title: string; subtitle?: string }) {
  return (
    <View style={{ marginBottom: 12 }}>
      <Text style={styles.sectionTitle}>{title}</Text>
      {subtitle ? <Text style={styles.sectionSubtitle}>{subtitle}</Text> : null}
    </View>
  );
}

function Button({ label, onPress, variant = 'primary', disabled, loading }: {
  label: string; onPress: () => void; variant?: 'primary' | 'secondary'; disabled?: boolean; loading?: boolean;
}) {
  const primary = variant === 'primary';
  return (
    <Pressable
      onPress={onPress}
      disabled={disabled}
      accessibilityRole="button"
      style={(state: any) => [
        styles.button,
        primary ? styles.buttonPrimary : styles.buttonSecondary,
        disabled && (primary ? styles.buttonPrimaryDisabled : styles.buttonSecondaryDisabled),
        !disabled && (state.pressed || state.hovered) && { opacity: 0.88 },
      ]}
    >
      {loading ? <ActivityIndicator color="#fff" style={{ marginRight: 10 }} /> : null}
      <Text style={[styles.buttonText, { color: primary ? '#fff' : C.primary }]}>{label}</Text>
    </Pressable>
  );
}

const LANGKAH = ['Unggah', 'Deteksi wajah', 'Klasifikasi', 'Grad-CAM'];

const TAHAP_KE_LANGKAH: Record<string, number> = { unggah: 0, antre: 1, deteksi: 1, klasifikasi: 2, ciri: 3, gradcam: 3, akhir: 3 };

function ProgressCard({ progress, tahap, detail, berjalan, sisa }:
  { progress: number; tahap: string; detail: string; berjalan: number; sisa: number | null }) {
  const aktif = TAHAP_KE_LANGKAH[tahap] ?? 0;
  return (
    <Card>
      <View style={styles.rowBetween}>
        <Text style={styles.sectionTitle}>Menganalisis</Text>
        <Text style={[styles.sectionTitle, { color: C.primary }]}>{Math.floor(progress)}%</Text>
      </View>
      <View style={styles.progressTrack}>
        <View style={[styles.progressFill, { width: `${Math.floor(progress)}%` }]} />
      </View>
      <View style={{ marginTop: 14, gap: 8 }}>
        {LANGKAH.map((l, i) => (
          <View key={l} style={styles.stepRow}>
            <View style={[styles.stepDot, i < aktif && styles.stepDone, i === aktif && styles.stepActive]}>
              <Text style={[styles.stepDotText, i <= aktif && { color: '#fff' }]}>{i < aktif ? '✓' : i + 1}</Text>
            </View>
            <Text style={[styles.stepText, i === aktif && { color: C.text, fontWeight: '600' }]}>{l}</Text>
          </View>
        ))}
      </View>
      {!!detail && <Text style={[styles.hint, { marginTop: 12, color: C.text }]}>{detail}</Text>}
      <Text style={[styles.hint, { marginTop: 4 }]}>
        Berjalan {Math.round(berjalan)} detik
        {sisa === null ? ' · menghitung sisa waktu' : sisa <= 1 ? ' · sebentar lagi' : ` · ± ${sisa} detik lagi`}
      </Text>
    </Card>
  );
}

function ResultCard({ result }: { result: any }) {
  const fake = result.prediction === 'FAKE';
  const warna = fake ? C.fake : C.real;
  const lr = result.likelihood_ratio;
  const idx = lr !== undefined ? indeksKategori(lr) : -1;
  return (
    <Card style={{ padding: 0, overflow: 'hidden' }}>
      <View style={[styles.verdict, { backgroundColor: fake ? C.fakeSoft : C.realSoft, borderBottomColor: warna }]}>
        <Text style={styles.verdictCaption}>Hasil</Text>
        <Text style={[styles.verdictLabel, { color: warna }]}>{fake ? 'PALSU' : 'ASLI'}</Text>
        <Text style={styles.verdictFile} numberOfLines={1}>{result.filename}</Text>
      </View>

      <View style={{ padding: 18 }}>
        <View style={styles.statRow}>
          <View style={styles.stat}>
            <Text style={styles.statLabel}>Keyakinan</Text>
            <Text style={[styles.statValue, { color: C.primary }]}>{persen(result.confidence)}</Text>
          </View>
          <View style={styles.statDivider} />
          <View style={styles.stat}>
            <Text style={styles.statLabel}>Waktu</Text>
            <Text style={[styles.statValue, { color: C.text }]}>{angka(result.processing_time ?? 0)} s</Text>
          </View>
        </View>

        <View style={[styles.rowBetween, styles.detailRow]}>
          <Text style={styles.lrTitle}>Skor terkalibrasi (peluang palsu)</Text>
          <Text style={styles.detailValue}>{persen(result.calibrated_probability)}</Text>
        </View>

        {lr !== undefined && (
          <View style={styles.lrBox}>
            <View style={styles.rowBetween}>
              <Text style={styles.lrTitle}>Rasio likelihood</Text>
              <Text style={styles.lrValue}>{formatLR(lr)}</Text>
            </View>
            <Text style={[styles.lrCategory, { color: warna }]}>
              Bukti {KATEGORI[idx].toLowerCase()} · {artiLR(lr)}
            </Text>
            <View style={styles.scale}>
              {KATEGORI.map((k, i) => (
                <View key={k} style={[styles.scaleSeg, { backgroundColor: i <= idx ? warna : '#E2E8F0', opacity: i <= idx ? 0.3 + 0.233 * i : 1 }]} />
              ))}
            </View>
            <View style={styles.rowBetween}>
              {KATEGORI.map((k, i) => (
                <Text key={k} style={[styles.scaleLabel, i === idx && { color: warna, fontWeight: '700' }]}>
                  {k}{'\n'}{RENTANG[i]}
                </Text>
              ))}
            </View>
            <Text style={styles.lrNote}>Ambang: LR &gt; 1 = PALSU, LR &lt; 1 = ASLI. Angka skala = berapa kali bukti lebih mendukung keputusan.</Text>
          </View>
        )}
      </View>
    </Card>
  );
}

function GradcamDetailCard({ metrics }: { metrics: any }) {
  const [terbuka, setTerbuka] = useState(false);
  return (
    <Card>
      <Pressable onPress={() => setTerbuka(!terbuka)} style={styles.rowBetween} accessibilityRole="button">
        <Text style={styles.sectionTitle}>Detail teknis Grad-CAM</Text>
        <Text style={styles.detailToggleText}>{terbuka ? '▲' : '▼'}</Text>
      </Pressable>
      {terbuka && <MetricsGrid metrics={metrics} />}
    </Card>
  );
}

function ErrorCard({ message }: { message: string }) {
  return (
    <Card style={{ borderColor: '#FCA5A5', backgroundColor: C.fakeSoft }}>
      <Text style={[styles.sectionTitle, { color: C.fake }]}>Video ditolak</Text>
      <Text style={[styles.hint, { color: '#7F1D1D', marginTop: 6 }]}>{message}</Text>
    </Card>
  );
}

function HowItWorks() {
  const butir = [['1', 'Pilih video'], ['2', 'Analisis 30 frame'], ['3', 'Lihat hasil']];
  return (
    <Card>
      <SectionTitle title="Cara pakai" />
      <View style={{ flexDirection: 'row', gap: 10 }}>
        {butir.map(([n, judul]) => (
          <View key={n} style={styles.howItem}>
            <View style={styles.howNum}><Text style={styles.howNumText}>{n}</Text></View>
            <Text style={styles.howTitle}>{judul}</Text>
          </View>
        ))}
      </View>
    </Card>
  );
}

function FrameAnalysis({ result }: { result: any }) {
  const [tab, setTab] = useState<'face' | 'cam'>('cam');
  const [selected, setSelected] = useState(0);
  const [gridWidth, setGridWidth] = useState(0);
  const frames: string[] = result.frames || [];
  const cams: string[] = result.gradcam_frames || [];
  const list = tab === 'cam' && cams.length ? cams : frames;
  const cols = gridWidth >= 560 ? 10 : gridWidth >= 420 ? 6 : 5;
  const gap = 6;
  const tile = gridWidth ? Math.floor((gridWidth - gap * (cols - 1)) / cols) : 0;
  const uri = (b64: string) => ({ uri: `data:image/jpeg;base64,${b64}` });

  return (
    <Card>
      <SectionTitle title="30 frame" />
      {cams.length > 0 && (
        <View style={styles.segment}>
          {[['cam', 'Grad-CAM'], ['face', 'Wajah']].map(([k, label]) => (
            <Pressable key={k} onPress={() => setTab(k as any)} style={[styles.segmentItem, tab === k && styles.segmentActive]}>
              <Text style={[styles.segmentText, tab === k && { color: C.text }]}>{label}</Text>
            </Pressable>
          ))}
        </View>
      )}

      {frames.length > 0 && (
        <View style={styles.compare}>
          {[['Wajah', frames[selected]], ['Grad-CAM', cams[selected]]].filter(([, b]) => b).map(([t, b]) => (
            <View key={t} style={{ flex: 1, alignItems: 'center' }}>
              <Image source={uri(b as string)} style={styles.compareImage} resizeMode="cover" />
              <Text style={styles.compareLabel}>{t} · frame {selected + 1}</Text>
            </View>
          ))}
        </View>
      )}

      <View style={[styles.grid, { gap }]} onLayout={(e: LayoutChangeEvent) => setGridWidth(e.nativeEvent.layout.width)}>
        {tile > 0 && list.map((b64, i) => (
          <Pressable key={`${tab}-${i}`} onPress={() => setSelected(i)} accessibilityLabel={`Frame ${i + 1}`}>
            <Image source={uri(b64)} style={[styles.tile, { width: tile, height: tile }, i === selected && styles.tileSelected]} />
          </Pressable>
        ))}
      </View>
    </Card>
  );
}

function MetricsGrid({ metrics }: { metrics: any }) {
  const isi = [
    ['Cakupan', 'Attention coverage', `${angka(metrics.avg_attention_coverage)}%`],
    ['Area salah', 'False region attention', `${angka(metrics.avg_fra)}%`],
    ['Intensitas', 'Activation intensity', angka(metrics.avg_activation_intensity, 2)],
    ['Deteksi', 'Manipulation detection rate', `${angka(metrics.mdr)}%`],
  ];
  return (
    <View style={{ marginTop: 16 }}>
      <View style={styles.metricGrid}>
        {isi.map(([label, en, value]) => (
          <View key={label} style={[styles.metric, { width: '48%' }]}>
            <Text style={styles.metricValue}>{value}</Text>
            <Text style={styles.metricLabel}>{label}</Text>
            <Text style={styles.metricEn}>{en}</Text>
          </View>
        ))}
      </View>
    </View>
  );
}

// ---------------------------------------------------------------------------
// Layar utama
// ---------------------------------------------------------------------------
export default function App() {
  const { width } = useWindowDimensions();
  const insets = useSafeAreaInsets();
  const wide = width >= BREAKPOINT_WIDE;
  const pad = width >= 1100 ? 32 : wide ? 24 : 16;

  const [videoFile, setVideoFile] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [progress, setProgress] = useState(0);
  const [tahap, setTahap] = useState('unggah');
  const [detail, setDetail] = useState('');
  const [berjalan, setBerjalan] = useState(0);
  const [sisa, setSisa] = useState<number | null>(null);

  const pickVideo = async () => {
    try {
      const picked = await DocumentPicker.getDocumentAsync({ type: 'video/*', copyToCacheDirectory: true });
      if (!picked.canceled && picked.assets?.length) {
        setVideoFile(picked.assets[0]);
        setResult(null);
      }
    } catch (err) {
      console.log('Gagal memilih video:', err);
    }
  };

  const handleUpload = async () => {
    if (!videoFile) return;
    setLoading(true);
    setResult(null);
    setProgress(0);
    setTahap('unggah');
    setDetail('Mengunggah video ke server');
    setBerjalan(0);
    setSisa(null);

    // Web mengirim objek File, Android/iOS mengirim uri berkas
    const formData = new FormData();
    if (videoFile.file) {
      formData.append('video', videoFile.file);
    } else {
      formData.append('video', { uri: videoFile.uri, name: videoFile.name || 'video', type: videoFile.mimeType || 'video/*' } as any);
    }
    try {
      const API_URL = process.env.EXPO_PUBLIC_API_URL || 'http://127.0.0.1:8000';
      // Server langsung mengembalikan nomor tugas, lalu kemajuan sebenarnya ditanyakan setiap detik
      const mulai = await axios.post(`${API_URL}/predict_async`, formData, { headers: { 'Content-Type': 'multipart/form-data' } });
      const jobId = mulai.data.job_id;
      const NAMA_TAHAP: Record<string, string> = {
        antre: 'Menunggu giliran', deteksi: 'Deteksi wajah', klasifikasi: 'Klasifikasi',
        ciri: 'Grad-CAM, menyiapkan ciri', gradcam: 'Grad-CAM', akhir: 'Menyusun hasil',
      };
      while (true) {
        await new Promise((r) => setTimeout(r, 1000));
        const { data } = await axios.get(`${API_URL}/progress/${jobId}`);
        if (data.status === 'done') {
          setProgress(100);
          setResult(data.hasil);
          break;
        }
        if (data.status === 'error') {
          setResult(data);
          break;
        }
        setProgress(data.persen);
        setTahap(data.tahap);
        setBerjalan(data.berjalan);
        // Sisa waktu hanya boleh turun supaya angkanya tidak naik turun; minimal 1 detik
        setSisa((lama) => (data.sisa === null ? lama : lama === null ? data.sisa : Math.max(1, Math.min(lama - 1, data.sisa))));
        const perFrame = data.tahap === 'deteksi' || data.tahap === 'ciri' || data.tahap === 'gradcam';
        setDetail(`${NAMA_TAHAP[data.tahap] ?? data.tahap}${perFrame ? `: frame ${data.selesai} dari ${data.total}` : ''}`);
      }
    } catch (error) {
      console.error(error);
      setResult({ status: 'error', message: 'Server tidak dapat dihubungi.' });
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setVideoFile(null);
    setResult(null);
    setProgress(0);
  };

  const sukses = result && result.status !== 'error';

  const kiri = (
    <View style={{ gap: 16 }}>
      <Card>
        <SectionTitle title="Video" />
        <Pressable onPress={pickVideo} disabled={loading} style={(s: any) => [styles.drop, videoFile && styles.dropFilled, (s.hovered || s.pressed) && !loading && { borderColor: C.primary }]}>
          <View style={[styles.dropIcon, videoFile && { backgroundColor: C.primary }]}>
            <Text style={[styles.dropIconText, videoFile && { color: '#fff' }]}>▶</Text>
          </View>
          {videoFile ? (
            <View style={{ flex: 1 }}>
              <Text style={styles.dropTitle} numberOfLines={1}>{videoFile.name}</Text>
              <Text style={styles.hint}>{ukuranBerkas(videoFile.size) || 'Siap dianalisis'}</Text>
            </View>
          ) : (
            <View style={{ flex: 1 }}>
              <Text style={styles.dropTitle}>Pilih video</Text>
              <Text style={styles.hint}>MP4, MOV, AVI</Text>
            </View>
          )}
        </Pressable>
        <View style={{ marginTop: 14 }}>
          <Button label={loading ? 'Memproses' : 'Deteksi'} onPress={handleUpload} disabled={!videoFile || loading} loading={loading} />
        </View>
      </Card>

      {loading && <ProgressCard progress={progress} tahap={tahap} detail={detail} berjalan={berjalan} sisa={sisa} />}
      {result?.status === 'error' && <ErrorCard message={result.message} />}
      {sukses && <ResultCard result={result} />}
      {sukses && <Button label="Video lain" variant="secondary" onPress={reset} />}
    </View>
  );

  const kanan = sukses ? (
    <View style={{ gap: 16 }}>
      {result.frames?.length > 0 && <FrameAnalysis result={result} />}
      {result.gradcam_metrics && <GradcamDetailCard metrics={result.gradcam_metrics} />}
    </View>
  ) : (
    <HowItWorks />
  );

  return (
    <View style={styles.screen}>
      <ScrollView contentContainerStyle={{ paddingTop: insets.top + (wide ? 28 : 16), paddingBottom: insets.bottom + 32, paddingHorizontal: pad }}>
        <View style={styles.container}>
          <View style={[styles.header, styles.headerBg]}>
            <View style={styles.logo}><Text style={styles.logoText}>DF</Text></View>
            <View style={{ flex: 1, minWidth: 0 }}>
              <Text style={[styles.title, wide && { fontSize: 24 }]}>Deteksi Awal Deepfake Face-Swap</Text>
              <Text style={styles.subtitle}>Hasil awal, perlu pemeriksaan lanjutan</Text>
            </View>
          </View>

          {wide ? (
            <View style={styles.columns}>
              <View style={{ flex: 5, minWidth: 0 }}>{kiri}</View>
              <View style={{ flex: 7, minWidth: 0 }}>{kanan}</View>
            </View>
          ) : (
            <View style={{ gap: 16 }}>
              {kiri}
              {kanan}
            </View>
          )}
        </View>
      </ScrollView>
    </View>
  );
}

const shadow = Platform.select({
  web: { boxShadow: '0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04)' } as any,
  default: { shadowColor: '#0F172A', shadowOpacity: 0.06, shadowRadius: 6, shadowOffset: { width: 0, height: 2 }, elevation: 2 },
});

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: C.bg },
  container: { width: '100%', maxWidth: 1180, alignSelf: 'center' },
  header: { flexDirection: 'row', alignItems: 'center', gap: 14, marginBottom: 20, padding: 18, borderRadius: 20 },
  headerBg: Platform.select({
    web: { backgroundImage: 'linear-gradient(135deg, #4F46E5 0%, #7C3AED 55%, #0D9488 130%)' } as any,
    default: { backgroundColor: '#4F46E5' },
  }) as any,
  logo: { width: 46, height: 46, borderRadius: 14, backgroundColor: 'rgba(255,255,255,0.18)', alignItems: 'center', justifyContent: 'center' },
  logoText: { color: '#fff', fontWeight: '800', fontSize: 17 },
  title: { fontSize: 20, fontWeight: '800', color: '#FFFFFF' },
  subtitle: { fontSize: 13, color: 'rgba(255,255,255,0.8)', marginTop: 2 },
  badge: { backgroundColor: C.warnSoft, borderColor: C.warnBorder, borderWidth: 1, paddingHorizontal: 12, paddingVertical: 6, borderRadius: 999 },
  badgeText: { color: C.warnText, fontWeight: '600', fontSize: 12 },
  columns: { flexDirection: 'row', gap: 20, alignItems: 'flex-start' },

  card: { backgroundColor: C.card, borderRadius: 16, borderWidth: 1, borderColor: C.border, padding: 18, ...shadow },
  sectionTitle: { fontSize: 16, fontWeight: '700', color: C.text },
  sectionSubtitle: { fontSize: 13, color: C.muted, marginTop: 2 },
  hint: { fontSize: 12.5, color: C.muted, lineHeight: 18 },
  rowBetween: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },

  drop: { flexDirection: 'row', alignItems: 'center', gap: 14, borderWidth: 1.5, borderStyle: 'dashed', borderColor: '#CBD5E1', borderRadius: 14, padding: 16, backgroundColor: '#F8FAFC' },
  dropFilled: { borderStyle: 'solid', borderColor: C.primarySoft, backgroundColor: '#F8FBFF' },
  dropIcon: { width: 44, height: 44, borderRadius: 12, backgroundColor: C.primarySoft, alignItems: 'center', justifyContent: 'center' },
  dropIconText: { color: C.primary, fontSize: 16 },
  dropTitle: { fontSize: 15, fontWeight: '600', color: C.text, marginBottom: 2 },

  button: { flexDirection: 'row', alignItems: 'center', justifyContent: 'center', paddingVertical: 14, borderRadius: 12, minHeight: 48 },
  buttonPrimary: { backgroundColor: C.primary },
  buttonPrimaryDisabled: { backgroundColor: '#C7C8F4' },
  buttonSecondary: { backgroundColor: C.card, borderWidth: 1, borderColor: C.primary },
  buttonSecondaryDisabled: { borderColor: '#C7C8F4' },
  buttonText: { fontSize: 15, fontWeight: '700' },

  progressTrack: { height: 10, backgroundColor: '#E2E8F0', borderRadius: 999, overflow: 'hidden', marginTop: 12 },
  progressFill: { height: '100%', backgroundColor: C.primary, borderRadius: 999 },
  stepRow: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  stepDot: { width: 22, height: 22, borderRadius: 11, backgroundColor: '#E2E8F0', alignItems: 'center', justifyContent: 'center' },
  stepDone: { backgroundColor: C.real },
  stepActive: { backgroundColor: C.primary },
  stepDotText: { fontSize: 11, fontWeight: '700', color: C.muted },
  stepText: { fontSize: 13, color: C.muted },

  verdict: { paddingVertical: 20, paddingHorizontal: 18, alignItems: 'center', borderBottomWidth: 3 },
  verdictCaption: { fontSize: 12, color: C.muted, textTransform: 'uppercase', letterSpacing: 1 },
  verdictLabel: { fontSize: 40, fontWeight: '900', letterSpacing: 2, marginVertical: 2 },
  verdictFile: { fontSize: 12, color: C.muted, maxWidth: '100%' },
  statRow: { flexDirection: 'row', alignItems: 'stretch' },
  stat: { flex: 1, alignItems: 'center' },
  statDivider: { width: 1, backgroundColor: C.border, marginHorizontal: 8 },
  statLabel: { fontSize: 12, color: C.muted, marginBottom: 4, textAlign: 'center' },
  statValue: { fontSize: 20, fontWeight: '800' },

  detailToggle: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginTop: 16, paddingVertical: 12, paddingHorizontal: 14, borderRadius: 12, borderWidth: 1, borderColor: C.border, backgroundColor: '#F8FAFC' },
  detailToggleText: { fontSize: 14, fontWeight: '700', color: C.primary },
  detailRow: { marginTop: 14, paddingHorizontal: 2 },
  detailValue: { fontSize: 18, fontWeight: '800', color: C.text },
  lrBox: { marginTop: 16, padding: 14, borderRadius: 12, backgroundColor: '#F8FAFC', borderWidth: 1, borderColor: C.border },
  lrTitle: { fontSize: 13, color: C.muted, fontWeight: '600' },
  lrValue: { fontSize: 22, fontWeight: '800', color: C.text },
  lrCategory: { fontSize: 14, fontWeight: '700', marginTop: 4, marginBottom: 10 },
  scale: { flexDirection: 'row', gap: 4, marginBottom: 4 },
  scaleSeg: { flex: 1, height: 8, borderRadius: 4 },
  scaleLabel: { flex: 1, fontSize: 11, color: C.muted, textAlign: 'center' },
  lrNote: { fontSize: 11, color: C.muted, marginTop: 10, paddingTop: 8, borderTopWidth: 1, borderTopColor: C.border, lineHeight: 16 },
  noteBox: { marginTop: 14, padding: 12, borderRadius: 10, backgroundColor: C.warnSoft, borderWidth: 1, borderColor: C.warnBorder },
  noteText: { fontSize: 12.5, color: C.warnText, lineHeight: 18, textAlign: 'center' },

  howItem: { flex: 1, alignItems: 'center', gap: 8, paddingVertical: 12, borderRadius: 14, backgroundColor: C.primarySoft },
  howNum: { width: 30, height: 30, borderRadius: 15, backgroundColor: C.primary, alignItems: 'center', justifyContent: 'center' },
  howNumText: { color: '#fff', fontWeight: '800' },
  howTitle: { fontSize: 13, fontWeight: '600', color: C.text, textAlign: 'center' },

  segment: { flexDirection: 'row', backgroundColor: '#F1F5F9', borderRadius: 10, padding: 4, marginBottom: 14 },
  segmentItem: { flex: 1, paddingVertical: 9, borderRadius: 8, alignItems: 'center' },
  segmentActive: { backgroundColor: C.card, ...shadow },
  segmentText: { fontSize: 13, fontWeight: '600', color: C.muted },
  compare: { flexDirection: 'row', gap: 12, marginBottom: 14 },
  compareImage: { width: '100%', aspectRatio: 1, maxWidth: 260, borderRadius: 12, backgroundColor: '#F1F5F9' },
  compareLabel: { fontSize: 12, color: C.muted, marginTop: 6, fontWeight: '600' },
  grid: { flexDirection: 'row', flexWrap: 'wrap' },
  tile: { borderRadius: 8, backgroundColor: '#F1F5F9', borderWidth: 2, borderColor: 'transparent' },
  tileSelected: { borderColor: C.primary },

  metricGrid: { flexDirection: 'row', flexWrap: 'wrap', justifyContent: 'space-between', rowGap: 10 },
  metric: { backgroundColor: '#F8FAFC', borderRadius: 12, borderWidth: 1, borderColor: C.border, padding: 14, alignItems: 'center' },
  metricValue: { fontSize: 22, fontWeight: '800', color: C.primary },
  metricLabel: { fontSize: 12.5, color: C.text, fontWeight: '600', marginTop: 4, textAlign: 'center' },
  metricEn: { fontSize: 11, color: C.muted, fontStyle: 'italic', textAlign: 'center' },
});
