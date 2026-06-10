import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

# Setup

os.makedirs('results', exist_ok=True)
sns.set_theme(style='darkgrid')


# Chargement des données

df = pd.read_csv('data/attacks_sample.csv')
# Filtrer l'IP du VPS AHHHHHHHHHHHH
df = df[df['src_ip'] != '172.252.236.68']
print(f"\n{'='*50}")
print(f"Dataset chargé : {len(df)} entrées")
print(f"Colonnes       : {list(df.columns)}")
print(f"Types honeypots: {df['type'].value_counts().to_dict()}")
print(f"{'='*50}\n")


# Feature engineering

le_type     = LabelEncoder()
le_protocol = LabelEncoder()
le_ip_rep   = LabelEncoder()

df['type_enc']     = le_type.fit_transform(df['type'].fillna('unknown'))
df['protocol_enc'] = le_protocol.fit_transform(df['protocol'].fillna('unknown'))
df['ip_rep_enc']   = le_ip_rep.fit_transform(df['ip_rep'].fillna('unknown'))

# Ratio port (feat supp)
df['dest_port'] = pd.to_numeric(df['dest_port'], errors='coerce').fillna(0)
df['src_port']  = pd.to_numeric(df['src_port'],  errors='coerce').fillna(0)
df['port_ratio'] = df['dest_port'] / (df['src_port'] + 1)

# Features finales
features = ['dest_port', 'src_port', 'type_enc', 'protocol_enc', 'ip_rep_enc', 'port_ratio']
X = df[features].fillna(0)


# Modèle isolation forest

model = IsolationForest(
    n_estimators=100,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)
df['anomaly']       = model.fit_predict(X)
df['anomaly_score'] = model.decision_function(X)  # score de confiance
df['anomaly_label'] = df['anomaly'].map({1: 'Normal', -1: 'Anomalie'})

n_anomaly = (df['anomaly'] == -1).sum()
n_normal  = (df['anomaly'] ==  1).sum()

print(f"\n{'='*50}")
print(f"Résultats Isolation Forest")
print(f"  Normal    : {n_normal:>7} ({n_normal/len(df)*100:.1f}%)")
print(f"  Anomalies : {n_anomaly:>7} ({n_anomaly/len(df)*100:.1f}%)")
print(f"{'='*50}")

print("\n=== Anomalies par type de honeypot ===")
print(df[df['anomaly']==-1]['type'].value_counts())

print("\n=== Top 10 ports destination suspects ===")
print(df[df['anomaly']==-1]['dest_port'].value_counts().head(10))

print("\n=== Réputation des IPs anormales ===")
print(df[df['anomaly']==-1]['ip_rep'].value_counts().head(10))

print("\n=== Top 10 connexions les plus suspectes ===")
top_suspicious = df[df['anomaly']==-1].nsmallest(10, 'anomaly_score')[
    ['timestamp','type','src_ip','dest_port','protocol','ip_rep','anomaly_score']
]
print(top_suspicious.to_string())


# Visualisations


# --- Figure 1 : Vue d'ensemble ---
fig = plt.figure(figsize=(16, 10))
gs  = gridspec.GridSpec(2, 3, figure=fig)
fig.suptitle('Honeypot ML Analysis — Isolation Forest', fontsize=16, fontweight='bold')

# Bar normal vs anomalie
ax1 = fig.add_subplot(gs[0, 0])
bars = ax1.bar(['Normal', 'Anomalie'], [n_normal, n_anomaly], color=['#2ecc71','#e74c3c'])
ax1.set_title('Classification globale')
ax1.set_ylabel('Nombre de connexions')
for bar, val in zip(bars, [n_normal, n_anomaly]):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
             f'{val:,}', ha='center', fontweight='bold')

# Anomalies par type
ax2 = fig.add_subplot(gs[0, 1])
df[df['anomaly']==-1]['type'].value_counts().plot(kind='bar', ax=ax2, color='#e74c3c')
ax2.set_title('Anomalies par honeypot')
ax2.set_ylabel('Nombre')
ax2.tick_params(axis='x', rotation=30)

# Top ports suspects
ax3 = fig.add_subplot(gs[0, 2])
df[df['anomaly']==-1]['dest_port'].value_counts().head(10).plot(kind='bar', ax=ax3, color='#e67e22')
ax3.set_title('Top 10 ports suspects')
ax3.set_ylabel('Nombre')
ax3.tick_params(axis='x', rotation=30)

# Scatter dest_port vs src_port
ax4 = fig.add_subplot(gs[1, 0:2])
normal_df  = df[df['anomaly']== 1]
anomaly_df = df[df['anomaly']==-1]
ax4.scatter(normal_df['dest_port'],  normal_df['src_port'],  c='#2ecc71', alpha=0.1, s=1,  label='Normal')
ax4.scatter(anomaly_df['dest_port'], anomaly_df['src_port'], c='#e74c3c', alpha=0.6, s=5,  label='Anomalie')
ax4.set_xlabel('Port destination')
ax4.set_ylabel('Port source')
ax4.set_title('Distribution des ports — Normal vs Anomalie')
ax4.legend()

# Distribution anomaly score
ax5 = fig.add_subplot(gs[1, 2])
ax5.hist(df[df['anomaly']== 1]['anomaly_score'], bins=50, color='#2ecc71', alpha=0.7, label='Normal')
ax5.hist(df[df['anomaly']==-1]['anomaly_score'], bins=50, color='#e74c3c', alpha=0.7, label='Anomalie')
ax5.set_title('Distribution des scores')
ax5.set_xlabel('Anomaly score')
ax5.set_ylabel('Fréquence')
ax5.legend()

plt.tight_layout()
plt.savefig('results/analysis.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nGraphique sauvegardé : results/analysis.png")

# --- Figure 2 : Heatmap par type et ip_rep ---
fig2, ax = plt.subplots(figsize=(10, 6))
pivot = df[df['anomaly']==-1].groupby(['type','ip_rep']).size().unstack(fill_value=0)
sns.heatmap(pivot, annot=True, fmt='d', cmap='Reds', ax=ax)
ax.set_title('Anomalies : Type honeypot × Réputation IP')
plt.tight_layout()
plt.savefig('results/heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("Heatmap sauvegardée : results/heatmap.png")


#Export final

df.to_csv('results/attacks_with_anomalies.csv', index=False)
print(f"\nDataset final sauvegardé : results/attacks_with_anomalies.csv")
print("Done !")