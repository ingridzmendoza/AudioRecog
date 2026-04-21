import torchaudio
import numpy
import soundfile as sf
import os
import librosa
import time

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import LinearSVC

# 1. DESCARGA DEL DATASET

dataset = torchaudio.datasets.SPEECHCOMMANDS(
    root="./data",
    url="speech_commands_v0.02",
    folder_in_archive="SpeechCommands",
    download=True
)

# 1.1
# Checar wavelengths promedio, descomentar si quieren tardar 3 días habiles en terminar el codigo

"""
lengths = []

for i in range(len(dataset)):
    filepath, sample_rate, label, speaker_id, utterance_number = dataset.get_metadata(i)

    full_path = os.path.join(dataset._archive, filepath)

    waveform, sample_rate = sf.read(full_path)

    if len(waveform.shape) == 1:
        waveform = waveform.reshape(1, -1)

    lengths.append(waveform.shape[1])

print("Min:", min(lengths)) # 3413
print("Max:", max(lengths)) # 16000
print("Promedio:", sum(lengths) / len(lengths)) # 15694

"""


# 2. FUNCIONES DE PREPROCESAMIENTO


# TODO antes de MFCC
# - Standarization-mono
# - Trimming
# - Normalization
# - Simple Noise reduction
# - Padding


# Padding para que todos lleguen al max length de 16000, Standarization

TARGET_LENGTH = 16000


def fix_length(waveform):
    length = waveform.shape[1]

    if length < TARGET_LENGTH:
        pad_size = TARGET_LENGTH - length

        # padding con ceros
        padding = numpy.zeros((1, pad_size))

        waveform = numpy.concatenate((waveform, padding), axis=1)

    return waveform

# Agregando padding + resample for 16k hz

# Metodos para pre process

def trim_silence(waveform, sr):
    y = waveform.flatten()

    y_trimmed, _ = librosa.effects.trim(y, top_db=20)

    return y_trimmed.reshape(1, -1)


def normalize(waveform):
    max_val = numpy.max(numpy.abs(waveform))

    if max_val > 0:
        waveform = waveform / max_val

    return waveform

def remove_dc_offset(waveform):
    return waveform - numpy.mean(waveform)

def preprocess(waveform, sample_rate):
    # mono
    if waveform.shape[0] > 1:
        waveform = numpy.mean(waveform, axis=0, keepdims=True)

    # trim silence
    waveform = trim_silence(waveform, sample_rate)

    # quitar DC offset,
    waveform = remove_dc_offset(waveform)

    # normalizar
    waveform = normalize(waveform)


    # padding
    waveform = fix_length(waveform)

    return waveform


X, y = [], []

# 3 Loop de MFCC + pre procesamiento

if os.path.exists('X_mfcc.npy') and os.path.exists('y_labels.npy'):
    print("Cargando MFCC desde disco...")
    X = numpy.load('X_mfcc.npy', allow_pickle=True)
    y = numpy.load('y_labels.npy', allow_pickle=True)
    t_mfcc = 874.0
    print(f"Listo: {X.shape}")

else:
    print("Extrayendo MFCC...")
    X, y = [], []
    t_mfcc_start = time.perf_counter()

    for i in range(len(dataset)):
        filepath, sample_rate, label, speaker_id, utterance_number = dataset.get_metadata(i)
        full_path = os.path.join(dataset._archive, filepath)
        waveform, sample_rate = sf.read(full_path)
        if len(waveform.shape) == 1:
            waveform = waveform.reshape(1, -1)
        waveform = preprocess(waveform, sample_rate)
        mfcc = librosa.feature.mfcc(y=waveform.flatten(), sr=sample_rate, n_mfcc=40)
        X.append(mfcc.flatten())
        y.append(label)
        if i % 5000 == 0:
            print(f"  Procesados: {i}/{len(dataset)}")

    t_mfcc_end = time.perf_counter()
    t_mfcc = t_mfcc_end - t_mfcc_start

    X = numpy.array(X)
    y = numpy.array(y)

    # GUARDAR para nunca repetir esto
    numpy.save('X_mfcc.npy', X)
    numpy.save('y_labels.npy', y)
    print(f"MFCC guardado! Tiempo: {t_mfcc:.2f}s")


#Hasta aqui lo he checado todo jeje


# 4. PREPARACION: ENCODING + SCALING + SPLIT

# Strings - números
le = LabelEncoder()
y_enc = le.fit_transform(y)

# Escalar (para svm...)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split: 65% train / 15% val / 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc, test_size=0.20, random_state=42, stratify=y_enc
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.1875, random_state=42, stratify=y_train
    # 0.1875 * 0.80 = 15% del total
)

print(f"\nTrain: {len(X_train)} - Val: {len(X_val)} - Test: {len(X_test)}")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 5. PRUEBA 1: SVM SIN PCA

print("\n" + "=" * 50)
print("PRUEBA 1: SVM sin PCA")
print("=" * 50)

t0 = time.perf_counter()
svm = LinearSVC(C=1.0, max_iter=2000, random_state=42)
svm.fit(X_train, y_train)
t_svm_train = time.perf_counter() - t0
print(f"SVM entrenado en {t_svm_train:.2f}s")


t0 = time.perf_counter()
y_pred_svm = svm.predict(X_test)
t_svm_test = time.perf_counter() - t0

acc_svm = accuracy_score(y_test, y_pred_svm)
cv_svm = cross_val_score(svm, X_scaled, y_enc, cv=cv, scoring='accuracy', n_jobs=-1)
print(f"CV SVM listo: {cv_svm.mean():.4f}")


print(f"Accuracy test:      {acc_svm:.4f}")
print(f"CV accuracy:        {cv_svm.mean():.4f} ± {cv_svm.std():.4f}")
print(f"Tiempo entrenamiento: {t_svm_train:.2f}s")
print(f"Tiempo test:          {t_svm_test:.4f}s")

# 6. PRUEBA 2: NEURAL NETWORK SIN PCA

print("\n" + "=" * 50)
print("PRUEBA 2: Neural Network sin PCA")
print("=" * 50)

t0 = time.perf_counter()
nn = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    activation='relu',
    max_iter=200,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1,
    learning_rate_init=0.001
)

print("Entrenando Neural Network...")
nn.fit(X_train, y_train)
t_nn_train = time.perf_counter() - t0
print(f"NN entrenada en {t_nn_train:.2f}s")

t0 = time.perf_counter()
y_pred_nn = nn.predict(X_test)
t_nn_test = time.perf_counter() - t0

acc_nn = accuracy_score(y_test, y_pred_nn)
print("Ejecutando cross-validation NN (puede tardar)...")
cv_nn = cross_val_score(nn, X_scaled, y_enc, cv=cv, scoring='accuracy', n_jobs=-1)
print(f"CV NN listo: {cv_nn.mean():.4f}")

print(f"Accuracy test:      {acc_nn:.4f}")
print(f"CV accuracy:        {cv_nn.mean():.4f} ± {cv_nn.std():.4f}")
print(f"Tiempo entrenamiento: {t_nn_train:.2f}s")
print(f"Tiempo test:          {t_nn_test:.4f}s")

# ============================================================
# 7. PCA + SVM + NN (varios componentes)
# ============================================================

print("\n" + "=" * 50)
print("PRUEBA 3 y 4: PCA + SVM / NN")
print("=" * 50)

pca_components = [50, 100, 150, 200, 300]
results = []

# Guardar resultados sin PCA también
results.append({
    'config': 'SVM (sin PCA)', 'n_comp': X.shape[1],
    'acc_test': acc_svm, 'cv_mean': cv_svm.mean(), 'cv_std': cv_svm.std(),
    't_train': t_svm_train, 't_test': t_svm_test
})
results.append({
    'config': 'NN (sin PCA)', 'n_comp': X.shape[1],
    'acc_test': acc_nn, 'cv_mean': cv_nn.mean(), 'cv_std': cv_nn.std(),
    't_train': t_nn_train, 't_test': t_nn_test
})

for n_comp in pca_components:
    print(f"\n  PCA n_components={n_comp}")

    pca = PCA(n_components=n_comp, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    var_exp = pca.explained_variance_ratio_.sum()
    print(f"    Varianza explicada: {var_exp * 100:.1f}%")

    Xp_train, Xp_test, yp_train, yp_test = train_test_split(
        X_pca, y_enc, test_size=0.20, random_state=42, stratify=y_enc
    )

    # SVM + PCA
    t0 = time.perf_counter()
    svm_pca = LinearSVC(C=1.0, max_iter=2000, random_state=42)
    svm_pca.fit(Xp_train, yp_train)
    tt_s_train = time.perf_counter() - t0

    t0 = time.perf_counter()
    yp_pred_svm = svm_pca.predict(Xp_test)
    tt_s_test = time.perf_counter() - t0

    acc_s = accuracy_score(yp_test, yp_pred_svm)
    cv_s = cross_val_score(svm_pca, X_pca, y_enc, cv=cv, n_jobs=-1)
    print(f"    SVM  acc={acc_s:.4f} | CV={cv_s.mean():.4f}±{cv_s.std():.4f} | train={tt_s_train:.2f}s")

    results.append({
        'config': f'SVM PCA={n_comp}', 'n_comp': n_comp,
        'acc_test': acc_s, 'cv_mean': cv_s.mean(), 'cv_std': cv_s.std(),
        't_train': tt_s_train, 't_test': tt_s_test
    })

    # NN + PCA
    t0 = time.perf_counter()
    nn_pca = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64), activation='relu',
        max_iter=200, random_state=42,
        early_stopping=True, validation_fraction=0.1,
        learning_rate_init=0.001
    )
    nn_pca.fit(Xp_train, yp_train)
    tt_n_train = time.perf_counter() - t0

    t0 = time.perf_counter()
    yp_pred_nn = nn_pca.predict(Xp_test)
    tt_n_test = time.perf_counter() - t0

    acc_n = accuracy_score(yp_test, yp_pred_nn)
    cv_n = cross_val_score(nn_pca, X_pca, y_enc, cv=cv, n_jobs=-1)
    print(f"    NN   acc={acc_n:.4f} | CV={cv_n.mean():.4f}±{cv_n.std():.4f} | train={tt_n_train:.2f}s")

    results.append({
        'config': f'NN PCA={n_comp}', 'n_comp': n_comp,
        'acc_test': acc_n, 'cv_mean': cv_n.mean(), 'cv_std': cv_n.std(),
        't_train': tt_n_train, 't_test': tt_n_test
    })

# ============================================================
# 8. GRAFICAS
# ============================================================

# GUARDAR TODO antes de graficar
import pickle

save_data = {
    # Resultados prueba 1
    'acc_svm': acc_svm,
    'cv_svm': cv_svm,
    't_svm_train': t_svm_train,
    't_svm_test': t_svm_test,
    'y_pred_svm': y_pred_svm,

    # Resultados prueba 2
    'acc_nn': acc_nn,
    'cv_nn': cv_nn,
    't_nn_train': t_nn_train,
    't_nn_test': t_nn_test,
    'y_pred_nn': y_pred_nn,

    # Compartidos
    'y_test': y_test,
    'class_names': le.classes_,
    't_mfcc': t_mfcc,

    # Loop PCA
    'results': results
}

with open('resultados_completos.pkl', 'wb') as f:
    pickle.dump(save_data, f)

print("Resultados guardados en resultados_completos.pkl")


class_names = le.classes_

# --- Matrices de confusión ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, (y_pr, title) in zip(axes, [
    (y_pred_svm, "SVM (sin PCA)"),
    (y_pred_nn, "NN (sin PCA)")
]):
    cm = confusion_matrix(y_test, y_pr)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=False, cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.tick_params(axis='x', rotation=45)
plt.suptitle("Matrices de Confusión", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.show()

# --- Accuracy vs componentes PCA ---
svm_rows = [r for r in results if 'SVM' in r['config']]
nn_rows = [r for r in results if 'NN' in r['config']]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, rows, label, color in zip(
        axes,
        [svm_rows, nn_rows],
        ['SVM', 'NN'],
        ['steelblue', 'darkorange']
):
    comps = [r['n_comp'] for r in rows]
    accs = [r['acc_test'] for r in rows]
    cvs = [r['cv_mean'] for r in rows]
    stds = [r['cv_std'] for r in rows]

    ax.plot(comps, accs, 'o-', color=color, label='Test Accuracy')
    ax.plot(comps, cvs, 's--', color=color, alpha=0.6, label='CV Accuracy')
    ax.fill_between(comps,
                    [c - s for c, s in zip(cvs, stds)],
                    [c + s for c, s in zip(cvs, stds)],
                    alpha=0.15, color=color)
    ax.set_xlabel("Componentes PCA")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{label}: Accuracy vs PCA", fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("accuracy_vs_pca.png", dpi=150)
plt.show()

# --- Tiempo de entrenamiento vs PCA ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot([r['n_comp'] for r in svm_rows], [r['t_train'] for r in svm_rows],
        'o-', color='steelblue', label='SVM')
ax.plot([r['n_comp'] for r in nn_rows], [r['t_train'] for r in nn_rows],
        's-', color='darkorange', label='NN')
ax.set_xlabel("Componentes PCA")
ax.set_ylabel("Tiempo de entrenamiento (s)")
ax.set_title("Tiempo de entrenamiento vs PCA", fontweight='bold')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("tiempo_vs_pca.png", dpi=150)
plt.show()

# ============================================================
# 9. TABLA DE RESULTADOS
# ============================================================

print("\n" + "=" * 80)
print(f"{'Modelo':<20} {'Features':>8} {'Test Acc':>9} {'CV Acc':>9} "
      f"{'CV±':>6} {'T.Train':>9} {'T.Test':>9}")
print("-" * 80)
for r in results:
    print(f"{r['config']:<20} {r['n_comp']:>8} {r['acc_test']:>9.4f} "
          f"{r['cv_mean']:>9.4f} {r['cv_std']:>6.4f} "
          f"{r['t_train']:>9.2f} {r['t_test']:>9.4f}")
print("=" * 80)
print(f"\nTiempo total extraccion MFCC: {t_mfcc:.2f}s")