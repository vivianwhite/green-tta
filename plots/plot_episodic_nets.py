import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import cblind as cb
import numpy as np

def pareto_frontier(energy, acc):
    """Indices of non-dominated points (minimize energy, maximize accuracy)."""
    keep, best = [], -np.inf
    for i in np.argsort(energy, kind="stable"):
        if acc[i] > best:          # strictly better than every cheaper point
            keep.append(i)
            best = acc[i]
    return keep

def draw_frontier(ax, df, exclude_prefix="oracle", staircase=True):
    pool = df[~df["method"].str.startswith(exclude_prefix)]   # deployable methods only
    idx = pareto_frontier(pool["kwh_mean"].to_numpy(), pool["acc_mean"].to_numpy())
    front = pool.iloc[idx].sort_values("kwh_mean")

    x, y = front["kwh_mean"].to_numpy(), front["acc_mean"].to_numpy()
    ax.plot(x, y, color="0.4", ls="--", lw=1, zorder=1)

plt.rcParams.update({"font.size": 16})
plt.rcParams.update({"axes.titlesize": 21})
plt.rcParams["font.family"] = "serif"
uparrow=f"\u2191"
rightarrow=f"\u2192"

methods = ['baseline', 'oracle_0.01', 'oracle_0.1', 'tent', 'eta', 'eata', 'sar', 'lame', 'foa', 'ltta']
names = ['Inference', 'Oracle (1%)', 'Oracle (10%)', 'Tent', 'ETA', 'EATA', 'SAR', 'LAME', 'FOA', 'L-TTA']
cb_colors, _ = cb.Colorplots().cblind(11)

style = pd.read_pickle(r'plots/style.pkl')

model_names = ['EfficientNet', 'ViT-S','MobileNet-C', 'MobileNet-H']
models = ['efficientnet', 'vit-s', 'mobilenet-conv', 'mobilenet-hybrid']
fig, axs = plt.subplots(2,2, figsize=(10,8))
axs[0, 0].sharex(axs[0, 1])
axs[1, 1].sharex(axs[1, 0])
axs[0, 0].sharey(axs[0, 1])
axs[1, 1].sharey(axs[1, 0])

i=0
for ax, model in zip(axs.flatten(), models):
      data = pd.read_csv(f"results/base/base_episodic_agg_log.csv")

      data_model = data[data['model'] == model]
      data_model = data_model[data_model['method']!='come']
      data_filtered = data_model[data_model['seed'] != 0]

      acc_results = data_filtered.groupby('method')['avg acc'].agg(['mean', 'std']).reset_index()
      acc_results.columns = ['method', 'acc_mean', 'acc_std']

      kwh_results = data_filtered.groupby('method')['avg kwh'].agg(['mean', 'std']).reset_index()
      kwh_results.columns = ['method', 'kwh_mean', 'kwh_std']

      time_results = data_filtered.groupby('method')['avg time'].agg(['mean', 'std']).reset_index()
      time_results.columns = ['method', 'time_mean', 'time_std']

      final_results = pd.merge(acc_results, kwh_results, on='method')

      time_results = pd.merge(final_results, time_results, on='method')

      time_results = time_results.drop(columns=["acc_std", "kwh_std"])
      print("MODEL: ", model)
      print(final_results)
      for _, row in final_results.iterrows():
                    m = row['method']
                    x, y = row['kwh_mean'], row['acc_mean']
                    xerr, yerr = row['kwh_std'], row['acc_std']
                    label_name, color, marker = style[m]
                    if m == 'baseline':
                        ax.scatter(x, y, s=150, color='black', marker='s', label='No Adaptation', zorder=0)
                    elif m == 'bn':
                        ax.scatter(x, y, s=150, color='black', marker='d', label='No Backpropagation', zorder=0)
                    elif m == 'eata':
                        ax.scatter(x, y, s=150, color='black', marker='o', label='Normalization Backpropagation', zorder=0)
                    elif m == 'ltta':
                        ax.scatter(x, y, s=150, color='black', marker='^', label='Subset Backpropagation', zorder=0)
                    ax.scatter(
                        x, y, s=150, color=color, marker=marker, label=label_name, edgecolor='k', linewidth=0.5
                    )
                    on_front = draw_frontier(ax, final_results, staircase=False)
                    ax.errorbar(
                      x=x, y=y, xerr=xerr, yerr=yerr,
                        fmt='none', ecolor='black', alpha=0.5, capsize=2, linewidth=1.0,zorder=0
                  )
      ax.set_title(model_names[i]+', episodic')
      ax.set_xlabel('Energy (kWh)')
      ax.set_ylabel(f'ImageNet-C Acc {rightarrow}')

      ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
      ax.grid(True, linestyle=':')
      i = i + 1

      groups = {}
      methods = {}
      group_labels = {'No Adaptation', 'No Backpropagation', 'Normalization Backpropagation', 'Subset Backpropagation'}
      for ax in axs.flat:
          handles, labels = ax.get_legend_handles_labels()
          for h, l in zip(handles, labels):
              if l in group_labels:
                  groups.setdefault(l, h) 
              else:
                  methods.setdefault(l, h)   # keep first handle seen for each label
      
      for leg in list(fig.legends):
          leg.remove()
      for ax in axs.flat:
          if ax.get_legend() is not None:
              ax.get_legend().remove()

      fig.legend(methods.values(), methods.keys(), title='Method',
                loc='center left', bbox_to_anchor=(1.01, 0.65))
      fig.legend(groups.values(), groups.keys(), title='Group', 
                loc='upper left', bbox_to_anchor=(1.01, 0.35))
      for leg in list(fig.legends):
          leg._legend_box.align = "left"

axs[0, 1].set_xlabel('')
axs[0, 0].set_xlabel('')
axs[0, 1].set_ylabel('')
axs[1, 1].set_ylabel('')
plt.tight_layout(pad=1.5)
plt.savefig('plots/episodic_benchmark.png', dpi=300, bbox_inches='tight')
