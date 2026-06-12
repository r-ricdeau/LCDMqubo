# coding:UTF-8
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.font_manager import FontProperties
sns.set_palette("bright")
sns.set_style("whitegrid")
fig = plt.figure(figsize=(11, 7))
fp = FontProperties(size=30)

original = np.array([ ])
random = np.array([ ])
chaos = np.array([])
plt.plot(np.arange(2000), original, label="Original", alpha=0.7, marker='x', markersize=15, linewidth=4.0, linestyle='dotted')
plt.plot(np.arange(2000), random, label="Random", alpha=0.7, marker='1', markersize=15, linewidth=4.0, linestyle='dashed')
plt.plot(np.arange(2000), chaos, label="Chaos", alpha=0.7, marker='+', markersize=15, linewidth=4.0)
plt.plot([0, 2000], [-33337, -33337], label="Optimal value", alpha=0.7, color="black", linewidth=4.0)
plt.xlabel("Steps", fontproperties=fp)
plt.ylabel("Objective function", fontproperties=fp)
plt.xticks([0, 500, 1000, 1500, 2000], fontproperties=fp)
plt.yticks(fontproperties=fp)
plt.legend(prop=fp, labelspacing=-0.1)
plt.savefig("plot.pdf", bbox_inches="tight")

