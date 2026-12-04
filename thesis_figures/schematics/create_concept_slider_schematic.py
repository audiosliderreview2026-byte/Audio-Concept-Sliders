from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
ROOT = Path(__file__).resolve().parents[1]
import os
FIG_OUT = Path(os.environ.get('THESIS_FIGURE_OUTPUT', ROOT / 'output')).resolve()
FIG_OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':14,'pdf.fonttype':42})
fig=plt.figure(figsize=(11.5,2.6));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,11.5),ylim=(0,2.6));ax.axis('off')
purple='#70539a';orange='#ab652f';blue='#2e6898'
ax.text(1.65,2.03,'Raw, uncooked food',ha='center',fontsize=17,color=purple)
ax.text(1.65,1.67,'Negative examples',ha='center',fontsize=13,color=purple)
ax.text(9.85,2.03,'Cooked, roasted food',ha='center',fontsize=17,color=orange)
ax.text(9.85,1.67,'Positive examples',ha='center',fontsize=13,color=orange)
ax.text(5.75,2.03,'Degree of cooking',ha='center',fontsize=17)
ax.plot([1.25,10.25],[1.16,1.16],color='#8796a5',lw=3,solid_capstyle='round')
for x,label in [(1.25,r'$\alpha<0$'),(5.75,r'$\alpha=0$'),(10.25,r'$\alpha>0$')]:
 ax.plot([x,x],[1.05,1.27],color='#556575',lw=1.2)
 ax.text(x,.65,label,ha='center',fontsize=18)
ax.add_patch(Circle((7.35,1.16),.13,color=blue,zorder=5))
ax.text(5.75,.14,'Continuous concept control during generation',ha='center',fontsize=14,color='#46515e')
fig.savefig(FIG_OUT/'concept_slider_principle.pdf',bbox_inches='tight',pad_inches=.04)
fig.savefig(FIG_OUT/'concept_slider_principle.png',bbox_inches='tight',pad_inches=.04,dpi=190)
