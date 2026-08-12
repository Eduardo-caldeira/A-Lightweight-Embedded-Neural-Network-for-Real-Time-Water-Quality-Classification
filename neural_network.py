import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
import random
import tensorflow as tf
from tensorflow.keras.utils import plot_model

arquivo_excel = "IA/base_classificada.xlsx"
df = pd.read_excel(arquivo_excel)

X = df[['ph', 'cor aparente', 'turbidez', 'precipitacao']].values
y = df['classe_corpo_agua'].values

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
unique_classes = list(encoder.classes_)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ==========================================
# CONFIGURAÇÃO DO K-FOLD STRATIFIED
# ==========================================
k_folds = 5
skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=SEED)

fold_no = 1
acc_per_fold = []
loss_per_fold = []

y_true_all = []
y_pred_all = []

def criar_modelo():
    model = Sequential([
        Dense(32, input_dim=4, activation='relu'),
        Dense(16, activation='relu'),
        Dense(len(unique_classes), activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

print(f"Iniciando Validação Cruzada com {k_folds} Folds...\n")

for train_index, val_index in skf.split(X, y_encoded):
    print(f'Treinando o fold {fold_no}...')
    
    X_train_fold, X_val_fold = X[train_index], X[val_index]
    
    y_train_fold = to_categorical(y_encoded[train_index], num_classes=len(unique_classes))
    y_val_fold = to_categorical(y_encoded[val_index], num_classes=len(unique_classes))
    
    model = criar_modelo()
    history = model.fit(X_train_fold, y_train_fold, epochs=100, batch_size=32, verbose=0) # verbose=0 para não poluir o terminal
    
    scores = model.evaluate(X_val_fold, y_val_fold, verbose=0)
    print(f'Score do fold {fold_no}: Loss: {scores[0]:.4f} - Acurácia: {scores[1]*100:.2f}%')
    
    acc_per_fold.append(scores[1] * 100)
    loss_per_fold.append(scores[0])
    
    y_pred_fold = model.predict(X_val_fold, verbose=0).argmax(axis=1)
    y_true_all.extend(y_encoded[val_index])
    y_pred_all.extend(y_pred_fold)
    
    fold_no += 1

# ==========================================
# RESULTADOS DO K-FOLD
# ==========================================
print('\n------------------------------------------------------------------------')
print('Média de resultados de todos os folds:')
print(f'> Acurácia: {np.mean(acc_per_fold):.2f}% (+/- {np.std(acc_per_fold):.2f}%)')
print(f'> Loss: {np.mean(loss_per_fold):.4f}')
print('------------------------------------------------------------------------\n')

print("Relatório de Classificação (Agregado de todos os Folds):")
print(classification_report(y_true_all, y_pred_all, target_names=unique_classes))

conf_matrix = confusion_matrix(y_true_all, y_pred_all)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=unique_classes, yticklabels=unique_classes)
plt.xlabel('Classe Prevista')
plt.ylabel('Classe Verdadeira')
plt.title('Matriz de Confusão Global (K-Fold)')
plt.show()

# =======================================================
# TREINAMENTO DO MODELO FINAL PARA EXPORTAÇÃO (.H5 e .TFLITE)
# =======================================================

print("\nTreinando o modelo final com 100% dos dados para exportação...")
y_one_hot_full = to_categorical(y_encoded)

modelo_final = criar_modelo()
modelo_final.fit(X, y_one_hot_full, epochs=100, batch_size=32, verbose=0)

modelo_final.save("modelo_classificacao_corpos_dagua.h5")

plot_model(modelo_final, to_file="modelo_grafo.png", show_shapes=True, show_layer_names=True, dpi=200)

converter_f = tf.lite.TFLiteConverter.from_keras_model(modelo_final)
tflite_float = converter_f.convert()

with open("modelo_classificacao_corpos_dagua.tflite", "wb") as f:
    f.write(tflite_float)