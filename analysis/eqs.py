import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['mathtext.fontset'] = 'stix'; plt.rcParams['font.family'] = 'STIXGeneral'
E = {
 1: r'$S(\mathbf{k},\mathbf{b})=\sum_{l=1}^{L}\left[\,k^{\mathrm{out}}_{l}\,\bar{k}^{\mathrm{in}}_{l}\,h_l\,b_l+64\,k^{\mathrm{out}}_{l}\right]$',
 2: r'$\min_{\mathbf{r}\in\mathcal{R}^{G},\ \mathbf{b}\in\mathcal{B}^{L}}\ \mathcal{D}(\mathbf{r},\mathbf{b})\quad\mathrm{s.t.}\quad S(\mathbf{r},\mathbf{b})\leq M,\qquad \hat{t}(\mathbf{r})\leq T^{\ast}\ \ \mathrm{(optional)}$',
 3: r'$\hat{w}=s_c\cdot\mathrm{clip}\left(\left\lfloor w/s_c\right\rceil,\,-Q_n,\,Q_p\right),\qquad Q_n=2^{b-1},\ Q_p=2^{b-1}-1$',
 4: r'$\delta(p,q)=\frac{1}{N}\sum_{n=1}^{N}\mathbf{1}\left[\arg\max\,p_n\neq\arg\max\,q_n\right]+0.05\,\mathrm{KL}\left(\sigma(p)\,\|\,\sigma(q)\right)$',
 5: r'$\mathcal{D}(\mathbf{r},\mathbf{b})\approx\sum_{g=1}^{G}P_g(r_g)+\sum_{l=1}^{L}Q_l\left(b_l\mid r_{g^{\mathrm{out}}(l)}\right)$',
 6: r'$\mathcal{F}_j(\rho)=\mathrm{Pareto}\left\{\left(c+c_j(\rho^{\prime},\rho,\theta),\ d+d_j(\rho^{\prime},\rho,\theta)\right):(c,d)\in\mathcal{F}_{j-1}(\rho^{\prime}),\ \theta\in\Theta_j,\ c+c_j\leq M\right\}$',
 7: r'$\hat{t}(\mathbf{r})=a\sum_{l=1}^{L}\tau_l\left(k^{\mathrm{in}}_l,k^{\mathrm{out}}_l\right)+\beta$',
 8: r'$\mathbf{x}_{\lambda}=\arg\min_{S(\mathbf{x})\leq M}\ \mathcal{D}(\mathbf{x})+\lambda\,a\sum_l\tau_l,\qquad \lambda^{\ast}=\min\left\{\lambda\geq0:\hat{t}(\mathbf{x}_{\lambda})\leq T^{\ast}\right\}$',
 9: r'$\mathcal{L}_{\mathrm{KD}}=\frac{1}{2}\,\mathrm{CE}(z,y)+\frac{1}{2}\,T^{2}\,\mathrm{KL}\left(\sigma(z_{t}/T)\,\|\,\sigma(z/T)\right),\qquad T=4$',
}
for k, s in E.items():
    fig = plt.figure(figsize=(0.01, 0.01)); fig.text(0, 0, s, fontsize=12)
    fig.savefig(f'figures/eq{k}.png', dpi=300, bbox_inches='tight', pad_inches=0.03, transparent=False, facecolor='white'); plt.close(fig)
print('ok')
