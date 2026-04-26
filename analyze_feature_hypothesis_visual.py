# Ключевой график для презентации:
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# График 1: Double Descent Silhouette
ax = axes[0]
sizes = [0, 1000, 2000, 4000]
syn_sil = [0.1212, 0.1908, 0.1726, 0.2088]
aug_sil = [0.1212, 0.2085, 0.2001, 0.2158]

ax.plot(sizes, syn_sil, 'o-', color='orange', linewidth=2, markersize=10, label='Synthetic')
ax.plot(sizes, aug_sil, 's--', color='green', linewidth=2, markersize=10, label='Augmented')
ax.axhline(y=0.1212, color='red', linestyle=':', alpha=0.5, label='Real baseline')
ax.set_xlabel('Number of extra samples')
ax.set_ylabel('Silhouette Score')
ax.set_title('Double Descent Confirmed', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# Аннотация провала
ax.annotate('DESCENT\n(noise dominates)', 
            xy=(2000, 0.1726), 
            xytext=(1500, 0.15),
            arrowprops=dict(arrowstyle='->', color='red'),
            fontsize=9, color='red')

# График 2: Feature Variance
ax = axes[1]
syn_var = [1.5821, 1.4393, 1.3972, 1.3644]
aug_var = [1.5821, 1.6989, 1.7074, 1.6001]

ax.plot(sizes, syn_var, 'o-', color='orange', linewidth=2, markersize=10, label='Synthetic')
ax.plot(sizes, aug_var, 's--', color='green', linewidth=2, markersize=10, label='Augmented')
ax.set_xlabel('Number of extra samples')
ax.set_ylabel('Feature Variance')
ax.set_title('Feature Space Compression', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('double_descent_evidence.png', dpi=150)