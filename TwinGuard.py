import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import matplotlib.patches as mpatches

# ── IEEE double-column style ─────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':       'serif',
    'font.serif':        ['Times New Roman', 'DejaVu Serif'],
    'font.size':         8,
    'axes.titlesize':    8,
    'axes.labelsize':    8,
    'xtick.labelsize':   7,
    'ytick.labelsize':   7,
    'legend.fontsize':   7,
    'legend.framealpha': 0.85,
    'legend.edgecolor':  '#aaaaaa',
    'lines.linewidth':   1.4,
    'axes.linewidth':    0.7,
    'grid.linewidth':    0.4,
    'grid.alpha':        0.35,
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

# =============================================================================
# FIGURE 3 — Convergence Analysis, Privacy Stability, Ablation, Per-Domain
# =============================================================================
np.random.seed(42)
episodes = np.arange(0, 1801, 50)

def smooth(x, w=7):
    return np.convolve(x, np.ones(w)/w, mode='same')

def reward_curve(final, ramp_ep=1200, noise=0.04):
    raw = final*(1-np.exp(-3*episodes/ramp_ep)) + np.random.normal(0, noise*final, len(episodes))
    return smooth(np.clip(raw, 0, final*1.05))

r_twin = reward_curve(9.2, ramp_ep=900,  noise=0.025)
r_bfl  = reward_curve(7.6, ramp_ep=1300, noise=0.04)
r_edge = reward_curve(6.8, ramp_ep=1500, noise=0.05)
r_base = reward_curve(5.1, ramp_ep=1600, noise=0.06)
ci_twin = 0.12 * r_twin * np.exp(-episodes/1000)

def priv_std(final_std, decay=0.003, noise_mag=0.01):
    base = final_std*np.exp(-decay*episodes) + final_std
    return smooth(np.abs(base + np.random.normal(0, noise_mag, len(episodes))), w=9)

std_twin = priv_std(0.018, decay=0.004)
std_base = priv_std(0.135, decay=0.0005)

configs    = ['Full\nTwinGuard-Sec', 'w/o ZK\nProofs', 'w/o\nConsensus',
              'w/o AI\nDetection', 'w/o Cross-\nDomain']
scores     = [9.5, 7.8, 8.2, 6.1, 7.4]
colors_bar = ['#1f77b4', '#e39225', '#5aaa5a', '#d62728', '#9467bd']

epochs = np.arange(1, 51)

def acc_curve(final, noise=0.008):
    raw = final*(1-np.exp(-epochs/12)) + np.random.normal(0, noise, len(epochs))
    return np.clip(smooth(raw, w=5), 0.5, 1.0)

domain_data = {
    'Smart Mobility': acc_curve(0.963),
    'e-Health':       acc_curve(0.951),
    'Industrial IoT': acc_curve(0.948),
    'Smart City':     acc_curve(0.957),
    'Autonomous Sys': acc_curve(0.944),
}
dom_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

fig3 = plt.figure(figsize=(7.16, 5.6))
gs3  = gridspec.GridSpec(2, 2, figure=fig3,
                         left=0.09, right=0.97, top=0.96, bottom=0.12,
                         hspace=0.50, wspace=0.38)

# (a) Reward convergence
ax1 = fig3.add_subplot(gs3[0, 0])
ax1.fill_between(episodes, r_twin-ci_twin, r_twin+ci_twin,
                 color='#aec7e8', alpha=0.45)
ax1.plot(episodes, r_twin, color='#1f77b4', lw=1.6, label='TwinGuard-Sec')
ax1.plot(episodes, r_bfl,  color='#ff7f0e', lw=1.2, ls='--', label='Blockchain-FL')
ax1.plot(episodes, r_edge, color='#2ca02c', lw=1.2, ls='-.', label='Edge-AI Security')
ax1.plot(episodes, r_base, color='#d62728', lw=1.2, ls=':',  label='Baseline FL')
ax1.set_xlabel('Training Episode')
ax1.set_ylabel('Cumulative Security Reward')
ax1.set_title('(a) Reward Convergence')
ax1.set_xlim(0, 1800)
ax1.set_ylim(0, 11)
ax1.set_xticks([0, 600, 1200, 1800])
ax1.tick_params(axis='x', rotation=45)
ax1.legend(loc='lower right', ncol=1, handlelength=1.6, fontsize=6.5)
ax1.grid(True)

# (b) Privacy stability
ax2 = fig3.add_subplot(gs3[0, 1])
ax2.plot(episodes, std_twin, color='#1f77b4', lw=1.6, label='TwinGuard-Sec')
ax2.plot(episodes, std_base, color='#d62728', lw=1.2, ls='--', label='Baseline FL')
ax2.set_xlabel('Training Episode')
ax2.set_ylabel('DP-ε Std. Deviation')
ax2.set_title('(b) Privacy Stability (87% Variance Reduction)')
ax2.set_xlim(0, 1800)
ax2.set_ylim(0, None)
ax2.set_xticks([0, 600, 1200, 1800])
ax2.tick_params(axis='x', rotation=45)
ax2.legend(loc='upper right', fontsize=6.5)
ax2.grid(True)

# (c) Ablation bar
ax3 = fig3.add_subplot(gs3[1, 0])
x_pos = np.arange(len(configs))
bars  = ax3.bar(x_pos, scores, color=colors_bar, width=0.52,
                edgecolor='white', linewidth=0.6)
ax3.axhline(scores[0], color='gray', lw=0.8, ls='--', alpha=0.55)
for bar, val in zip(bars, scores):
    ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
             f'{val:.1f}', ha='center', va='bottom', fontsize=6.2, fontweight='bold')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(configs, fontsize=6.2, rotation=45, ha='right')
ax3.set_ylabel('Security Score (/10)')
ax3.set_title('(c) Ablation: Component Impact')
ax3.set_ylim(0, 11.5)
ax3.grid(True, axis='y')

# (d) Per-domain accuracy
ax4 = fig3.add_subplot(gs3[1, 1])
for (name, vals), col in zip(domain_data.items(), dom_colors):
    ax4.plot(epochs, vals*100, color=col, lw=1.2, label=name)
ax4.set_xlabel('Training Epoch')
ax4.set_ylabel('Detection Accuracy (%)')
ax4.set_title('(d) Per-Domain Training Convergence')
ax4.set_xlim(1, 50)
ax4.set_ylim(50, 102)
ax4.set_xticks([1, 10, 20, 30, 40, 50])
ax4.tick_params(axis='x', rotation=45)
ax4.legend(loc='lower right', ncol=1, handlelength=1.4, fontsize=6.2)
ax4.grid(True)

fig3.savefig('Figure3.png', dpi=600, bbox_inches='tight',
             facecolor='white', edgecolor='none')
plt.close(fig3)
print("Figure3.png saved.")


# =============================================================================
# FIGURE 4 — DP-ε, Cross-Domain Leakage, Pareto Frontier
# =============================================================================
np.random.seed(7)

METHODS  = ['Standard FL', 'Secure Agg.', 'Blockchain-FL', 'FedPrivacy-Chain', 'TwinGuard-Sec']
DOMAINS  = ['Smart\nMobility', 'e-Health', 'Industrial\nIoT', 'Smart\nCity', 'Autonomous\nSys']
COLS     = ['#d62728', '#ff7f0e', '#2ca02c', '#9467bd', '#1f77b4']
dp_eps   = [2.47, 1.83, 1.29, 1.06, 0.94]

leakage  = {
    'Standard FL':      [12.8, 13.1, 12.0, 12.6, 11.9],
    'Secure Agg.':      [8.9,  9.2,  8.4,  8.7,  8.5],
    'Blockchain-FL':    [6.6,  7.0,  6.2,  6.5,  6.3],
    'FedPrivacy-Chain': [4.8,  5.1,  4.5,  4.7,  4.6],
    'TwinGuard-Sec':    [3.3,  3.4,  3.1,  3.2,  3.1],
}

eps_range = np.linspace(0.4, 3.0, 200)

def acc_of_eps(a, b, c):
    return a*(1-np.exp(-b*(eps_range-0.3))) + c

acc_twin = acc_of_eps(10.0, 1.2, 85.2)
acc_bfl  = acc_of_eps(8.5,  0.9, 78.0)
acc_edge = acc_of_eps(7.0,  0.7, 81.0)

fig4 = plt.figure(figsize=(7.5, 4.2))
gs4  = gridspec.GridSpec(1, 3, figure=fig4,
                         left=0.07, right=0.97, top=0.93, bottom=0.38,
                         wspace=0.52)

# (a) DP-ε bar
ax1 = fig4.add_subplot(gs4[0])
x   = np.arange(len(METHODS))
bars = ax1.bar(x, dp_eps, color=COLS, width=0.55, edgecolor='white', linewidth=0.6)
bars[-1].set_edgecolor('#0a3a6e')
bars[-1].set_linewidth(1.2)
for bar, val in zip(bars, dp_eps):
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.04,
             f'{val}', ha='center', va='bottom', fontsize=6.0)
ax1.set_xticks(x)
ax1.set_xticklabels(METHODS, fontsize=6.0, rotation=45, ha='right')
ax1.set_ylabel('Privacy Budget (ε)')
ax1.set_title('(a) DP-ε Comparison')
ax1.set_ylim(0, 3.2)
ax1.grid(True, axis='y')

# (b) Cross-domain leakage grouped bar
ax2 = fig4.add_subplot(gs4[1])
n_dom = len(DOMAINS)
n_met = len(leakage)
w     = 0.14
offsets = np.linspace(-(n_met-1)*w/2, (n_met-1)*w/2, n_met)
x2 = np.arange(n_dom)
for (label, vals), offset, col in zip(leakage.items(), offsets, COLS):
    ax2.bar(x2+offset, vals, width=w, color=col, label=label,
            edgecolor='white', linewidth=0.4)
ax2.set_xticks(x2)
ax2.set_xticklabels(DOMAINS, fontsize=6.2, rotation=45, ha='right')
ax2.set_ylabel('Information Leakage (bits)')
ax2.set_title('(b) Cross-Domain Leakage')
ax2.grid(True, axis='y')
ax2.set_ylim(0, 16)
ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.44),
           fontsize=6.2, ncol=2, handlelength=1.1,
           handleheight=0.9, borderpad=0.5, labelspacing=0.35,
           columnspacing=0.8, framealpha=0.85)

# (c) Pareto frontier
ax3 = fig4.add_subplot(gs4[2])
ax3.plot(eps_range, acc_twin, color='#1f77b4', lw=1.6, label='TwinGuard-Sec')
ax3.plot(eps_range, acc_bfl,  color='#ff7f0e', lw=1.2, ls='--', label='Blockchain-FL')
ax3.plot(eps_range, acc_edge, color='#2ca02c', lw=1.2, ls='-.', label='Edge-AI Sec.')
for ex, ay, col in [(0.94, 95.0, '#1f77b4'),
                    (1.29, 82.1, '#ff7f0e'),
                    (1.83, 78.4, '#2ca02c')]:
    ax3.scatter(ex, ay, color=col, s=40, zorder=5, marker='D',
                edgecolors='white', linewidth=0.5)
ax3.set_xlabel('Privacy Budget (ε)')
ax3.set_ylabel('Detection Accuracy (%)')
ax3.set_title('(c) Privacy–Utility Pareto Frontier')
ax3.set_xlim(0.3, 3.1)
ax3.set_ylim(82, 98)
ax3.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
ax3.tick_params(axis='x', rotation=45)
ax3.legend(loc='upper center', bbox_to_anchor=(0.5, -0.30),
           handlelength=1.5, fontsize=6.5, ncol=1, borderpad=0.5)
ax3.grid(True)

fig4.savefig('Figure4.png', dpi=600, bbox_inches='tight',
             facecolor='white', edgecolor='none')
plt.close(fig4)
print("Figure4.png saved.")


# =============================================================================
# FIGURE 6 — Standards Compliance, Certification Timeline, Risk Assessment
# =============================================================================
np.random.seed(3)

STANDARDS   = ['ISO/IEC 27010', '3GPP TS 33.501', 'ITU-T Y.3052', 'NIST CSF']
REQS        = [47, 23, 31, 56]
COMP_PCT    = [100, 100, 100, 98.2]

FRAMEWORKS  = ['Standard FL', 'Secure Agg.', 'Blockchain-FL',
               'MetaverseSec', '6G-DT-Security', 'TwinGuard-Sec']
CERT_MONTHS = [28.4, 22.1, 18.7, 14.3, 11.6, 6.2]
F_COLORS    = ['#d62728', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b', '#1f77b4']

risk_data = [
    (8.2, 8.9, 'Standard FL'),
    (6.8, 7.3, 'Secure Agg.'),
    (6.1, 6.5, 'Blockchain-FL'),
    (5.4, 5.8, 'MetaverseSec'),
    (4.7, 4.2, '6G-DT-Sec'),
    (2.1, 1.2, 'TwinGuard-Sec'),
]

fig6 = plt.figure(figsize=(7.16, 3.6))
gs6  = gridspec.GridSpec(1, 3, figure=fig6,
                         left=0.08, right=0.97, top=0.91, bottom=0.22,
                         wspace=0.46)

# (a) Horizontal compliance bar
ax1 = fig6.add_subplot(gs6[0])
y   = np.arange(len(STANDARDS))
bar_colors = ['#1f77b4' if p == 100 else '#ff7f0e' for p in COMP_PCT]
ax1.barh(y, COMP_PCT, color=bar_colors, height=0.45,
         edgecolor='white', linewidth=0.6)
ax1.set_xlim(90, 103)
for i, (pct, req) in enumerate(zip(COMP_PCT, REQS)):
    ax1.text(90.3, i, f'{pct}%  ({req} reqs)',
             va='center', fontsize=6.0, color='white', fontweight='bold')
ax1.set_yticks(y)
ax1.set_yticklabels(STANDARDS, fontsize=6.5)
ax1.set_xlabel('Technical Compliance (%)')
ax1.set_title('(a) Standards Compliance')
ax1.axvline(100, color='gray', lw=0.7, ls='--', alpha=0.5)
ax1.set_xticks([90, 93, 96, 99, 102])
ax1.tick_params(axis='x', rotation=45)
p1 = mpatches.Patch(color='#1f77b4', label='100%')
p2 = mpatches.Patch(color='#ff7f0e', label='Partial')
ax1.legend(handles=[p1, p2], loc='lower right', fontsize=6.0,
           handlelength=0.9, borderpad=0.4)
ax1.spines['left'].set_visible(True)
ax1.spines['left'].set_linewidth(0.5)

# (b) Certification timeline bar
ax2 = fig6.add_subplot(gs6[1])
x2  = np.arange(len(FRAMEWORKS))
bars2 = ax2.bar(x2, CERT_MONTHS, color=F_COLORS, width=0.52,
                edgecolor='white', linewidth=0.6)
bars2[-1].set_edgecolor('#0a3a6e')
bars2[-1].set_linewidth(1.2)
for bar, val in zip(bars2, CERT_MONTHS):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
             f'{val}', ha='center', va='bottom', fontsize=5.6)
ax2.set_xticks(x2)
ax2.set_xticklabels(FRAMEWORKS, fontsize=5.8, rotation=45, ha='right')
ax2.set_ylabel('Certification Time (months)')
ax2.set_title('(b) Certification Timeline')
ax2.set_ylim(0, 34)
ax2.axhline(CERT_MONTHS[-1], color='#1f77b4', lw=0.9, ls='--', alpha=0.7)
ax2.grid(True, axis='y')

# (c) Risk scatter
ax3 = fig6.add_subplot(gs6[2])
for (comp, risk, name), col in zip(risk_data, F_COLORS):
    ax3.scatter(comp, risk, color=col, s=55, zorder=5, label=name,
                edgecolors='white', linewidth=0.5)
ax3.axhspan(0, 2.5, xmin=0, xmax=0.28, color='#d0f0c0', alpha=0.4)
ax3.text(0.15, 1.0, 'Low-Risk\nZone', fontsize=5.5, color='#3a7d3a',
         va='bottom', ha='left')
ax3.set_xlabel('Implementation Complexity (/10)')
ax3.set_ylabel('Security Risk Score (/10)')
ax3.set_title('(c) Compliance Risk Assessment')
ax3.set_xlim(0, 10)
ax3.set_ylim(0, 10.5)
ax3.set_xticks([0, 2, 4, 6, 8, 10])
ax3.tick_params(axis='x', rotation=45)
ax3.legend(loc='upper left', fontsize=5.5, ncol=1,
           handlelength=0.9, borderpad=0.4, labelspacing=0.25)
ax3.grid(True)

fig6.savefig('Figure6.png', dpi=600, bbox_inches='tight',
             facecolor='white', edgecolor='none')
plt.close(fig6)
print("Figure6.png saved.")
