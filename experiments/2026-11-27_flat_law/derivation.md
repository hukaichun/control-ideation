# 微分平坦與現行控制律（逐步推導）

2026-11-27，使用者要求「一步一步來，寫成 latex md」。

標示規則：
- **（已驗證）**：用數值微分比對過（`check_omega_z.py`）。
- **（推導）**：由前一步直接微分得到，沒有另外驗證。
- **（程式）**：照 `examples/flat_el_policy.py` 實際寫的內容。

---

## 0. 符號

| 符號 | 意義 |
|---|---|
| $p \in \mathbb{R}^3$ | 位置（世界座標） |
| $v, a, j, s$ | $\dot p, \ddot p, \dddot p, p^{(4)}$（速度、加速度、jerk、snap） |
| $\psi$ | 偏航角（機頭朝向）。$\varphi$ 保留給路線的隱函數 $\varphi(p)=0$ |
| $e_3 = (0,0,1)^\top$ | 世界的鉛直方向 |
| $g$ | 重力加速度 |
| $c$ | 總推力 ÷ 質量（m/s²） |
| $z_b$ | 機身 z 軸（推力方向，世界座標） |
| $R = [x_b\ y_b\ z_b]$ | 姿態 |
| $\omega$ | 角速度。機身座標分量寫成 $\omega_x,\omega_y,\omega_z$；世界座標向量寫成 $\omega_w = R\,\omega$ |
| $\alpha = \dot\omega$ | 角加速度 |
| $\tau$ | 力矩（機身座標） |
| $J$ | 慣量 $\mathrm{diag}(J_{xy}, J_{xy}, J_z)$ |
| $u_1..u_4$ | 四顆馬達的推力 |

---

## 1. 剛體模型

$$
\ddot p = c\,z_b - g\,e_3, \qquad
\dot z_b = \omega_w \times z_b, \qquad
J\dot\omega + \omega \times J\omega = \tau .
$$

物理輸入有兩個：$c$ 和 $\tau$。四顆馬達推力和它們的關係是混控矩陣：

$$
\begin{bmatrix} m c \\ \tau \end{bmatrix} = M_x \begin{bmatrix} u_1 \\ u_2 \\ u_3 \\ u_4 \end{bmatrix}.
$$

剛體狀態 $(p, v, R, \omega)$ 共 $3+3+3+3 = 12$ 維。

---

## 2. 平坦輸出

$$
\sigma = (p,\ \psi) \in \mathbb{R}^4 .
$$

所有狀態和輸入，都可以寫成 $\sigma$ 和它各階導數的函數。下面逐階列出。

---

## 3. 逐階

### 第 0 階：$(p,\ \psi)$

位置、機頭朝向。

### 第 1 階：$(\dot p,\ \dot\psi)$

$v = \dot p$。$\dot\psi$ 會用在第 3 階的 $\omega_z$。

### 第 2 階：$(\ddot p,\ \ddot\psi)$

**推力和推力方向**（推導）：

$$
t = a + g\,e_3, \qquad c = \lVert t \rVert, \qquad z_b = \frac{t}{c}.
$$

**姿態**（我在 `formula_h.py` 用的建法）：

$$
x_c = (\cos\psi,\ \sin\psi,\ 0)^\top,\qquad
y_b = \frac{z_b \times x_c}{\lVert z_b \times x_c \rVert},\qquad
x_b = y_b \times z_b .
$$

等價的寫法：$x_b$ 是 $x_c$ 投影到垂直 $z_b$ 的平面後再正規化，

$$
u = x_c - (z_b\!\cdot\! x_c)\,z_b,\qquad x_b = \frac{u}{\lVert u\rVert},\qquad \lVert u \rVert = \sqrt{1-(z_b\!\cdot\!x_c)^2}.
$$

（當 $z_b \parallel x_c$，也就是機身傾斜 90° 且朝向 $x_c$ 時，這個建法會奇異。）

輸入 $c$ 在這一階出現。

### 第 3 階：$(\dddot p,\ \dddot\psi)$

對 $a = c\,z_b - g e_3$ 微分（推導）：

$$
j = \dot c\, z_b + c\,\dot z_b .
$$

因為 $z_b \cdot \dot z_b = 0$：

$$
\dot c = z_b \cdot j, \qquad \dot z_b = \frac{j - \dot c\, z_b}{c}.
$$

**側向角速度**（推導）。由 $\dot z_b = \omega_w \times z_b$，垂直 $z_b$ 的角速度是

$$
\omega_{w,\perp} = z_b \times \dot z_b, \qquad \omega_x = \omega_{w,\perp}\cdot x_b,\quad \omega_y = \omega_{w,\perp}\cdot y_b .
$$

**繞機身 z 軸的角速度**（已驗證，對應第 2 階的姿態建法），其中 $y_c = (-\sin\psi,\ \cos\psi,\ 0)^\top$：

$$
\omega_z = y_b \cdot \dot x_b
= \frac{\dot\psi\,(y_b\!\cdot\! y_c) - (z_b\!\cdot\! x_c)\,(y_b\!\cdot\!\dot z_b)}{\sqrt{1-(z_b\!\cdot\!x_c)^2}} .
$$

> 我之前照記憶寫的 $\omega_z = \dot\psi\,(e_3\cdot z_b)$ 是錯的：用數值微分比對，在我的建法和 Mellinger 的建法下都對不上。

$\dddot\psi$ 不需要。

### 第 4 階：$(p^{(4)},\ \psi^{(4)})$

對 $j = \dot c z_b + c \dot z_b$ 微分（推導）：

$$
s = \ddot c\, z_b + 2\dot c\, \dot z_b + c\, \ddot z_b,
\qquad \ddot z_b = \dot\omega_w \times z_b + \omega_w \times \dot z_b .
$$

**推力的二次變化率**。點乘 $z_b$，並用 $z_b\cdot\ddot z_b = -\lVert \dot z_b\rVert^2$：

$$
\ddot c = z_b\cdot s + c\,\lVert \dot z_b \rVert^2 .
$$

**側向角加速度**：

$$
\dot\omega_w \times z_b = \frac{s - \ddot c\, z_b - 2\dot c\,\dot z_b}{c} - \omega_w\times\dot z_b
\quad\Longrightarrow\quad
\dot\omega_{w,\perp} = z_b \times \Big( \frac{s - \ddot c\, z_b - 2\dot c\,\dot z_b}{c} - \omega_w\times\dot z_b \Big).
$$

**繞機身 z 軸的角加速度**（推導）：

$$
\alpha_z = \frac{d}{dt}\,\omega_z .
$$

$\omega_z$ 裡含 $\dot z_b$（第 3 階），所以 $\alpha_z$ 除了 $\ddot\psi$，也用到 $s$。

**力矩和馬達**（推導）：

$$
\tau = J\alpha + \omega\times J\omega, \qquad
u = M_x^{-1}\begin{bmatrix} m c \\ \tau \end{bmatrix}.
$$

$\psi^{(4)}$ 不需要。

---

## 4. 整理

### 每個量用到哪幾階

| 量 | $p$ 的導數 | $\psi$ 的導數 |
|---|---|---|
| $c,\ z_b$ | $a$ | — |
| $R$ | $a$ | $\psi$ |
| $\dot c,\ \omega_x,\ \omega_y$ | $a, j$ | $\psi$（$\omega_x,\omega_y$ 要投影到 $x_b,y_b$） |
| $\omega_z$ | $a, j$ | $\psi, \dot\psi$ |
| $\ddot c,\ \alpha_x,\ \alpha_y$ | $a, j, s$ | $\psi, \dot\psi$ |
| $\alpha_z$ | $a, j, s$ | $\psi, \dot\psi, \ddot\psi$ |
| $\tau,\ u_1..u_4$ | $a, j, s$ | $\psi, \dot\psi, \ddot\psi$ |

### 輸入在哪一階出現

| 輸入 | 出現的階 |
|---|---|
| $c$ | 第 2 階（$\ddot p$） |
| $\tau_z$ | 第 2 階（$\ddot\psi$） |
| $\tau_x,\ \tau_y$ | 第 4 階（$p^{(4)}$） |

### 狀態的維度

- 剛體狀態 $(p, v, R, \omega)$：12 維。
- 平坦座標 $(p, v, a, j, \psi, \dot\psi)$：$3+3+3+3+1+1 = 14$ 維。
- 多出的 2 維是 $c$ 和 $\dot c$：
  - $a$ 的大小是 $c$（輸入）；
  - $j$ 沿 $z_b$ 的分量是 $\dot c$（輸入的變化率）。
- 要讓 $(p,v,a,j)$ 當狀態，就得把 $c,\dot c$ 也當成狀態，也就是在推力前面接兩個積分器，新的輸入改成 $\ddot c$（動態延伸）。

---

## 5. 現行控制律（程式）

### 5.1 用到的階

| 階 | 用法 |
|---|---|
| 0 | $p$：路線 $\varphi(p)=0$，速度場 $V(p)$ |
| 1 | $v$：讀狀態 |
| 2 | $a$：讀加速度計（`meas_a=True`），外力包含在裡面 |
| 3 | $j = \dot c\,z_b + c\,(\omega_w\times z_b)$：$\omega_w$ 來自陀螺儀；$c, \dot c$ 是兩個積分器的狀態 |
| 4 | $w = s$：**輸出** |
| $\psi$ 各階 | 不使用 |

### 5.2 拉格朗日量（吃 $p, v, a$）

$\varphi', \varphi''$ 是 $\varphi(p(t))$ 的時間導數。$H = \tfrac12\lVert v\rVert^2 + V(p)$ 是能量，$\hat v = v/\lVert v\rVert$。

$$
\mu = \hat v\cdot\big(a + \nabla V\big) \qquad (\dot H = \lVert v\rVert\,\mu),
$$

$$
L = \tfrac12\lVert\varphi''\rVert^2 - 3\omega_p^2\lVert\varphi'\rVert^2 + \tfrac12\omega_p^4\lVert\varphi\rVert^2 + \tfrac12\mu^2 .
$$

### 5.3 廣義力（吃 $p, v, a, j$）

$$
Q = \nabla\varphi^\top\big(-4\omega_p\,\varphi''' - 4\omega_p^3\,\varphi'\big)
+ \hat v\Big(-3\omega_H\,\dot\mu - (3\omega_H^2 - V_{tt})\,\mu - \omega_H^3\,\frac{H-H^*}{\lVert v\rVert}\Big),
$$

其中 $V_{tt} = \hat v^\top \nabla^2 V\,\hat v$。極點：側向 $(\lambda+\omega_p)^4$，$\omega_p = 16$；能量 $(\lambda+\omega_H)^3$，$\omega_H = 12$。

### 5.4 E-L 方程式，解出 snap

$$
L_p - \frac{d}{dt}L_v + \frac{d^2}{dt^2}L_a = Q .
$$

$s$ 只出現在 $\frac{d^2}{dt^2}L_a$ 裡，而且是線性的（係數 $M = L_{aa}$）：

$$
w = M^{-1}\Big[\,Q - L_p + \frac{d}{dt}L_v - \Big(\frac{d^2}{dt^2}L_a\Big)_{s=0}\Big].
$$

### 5.5 snap 換成實際輸入（第 4 階的公式反過來用）

$$
\ddot c = z_b\cdot w + c\,\lVert \omega_w\times z_b\rVert^2,
$$

$$
r = w - 2\dot c\,(\omega_w\times z_b) - c\,\omega_w\times(\omega_w\times z_b),\qquad
r_\perp = r - (z_b\cdot r)\,z_b,
$$

$$
\alpha_{xy} = \Big[R^\top\,\frac{z_b\times r_\perp}{\max(c,1)}\Big]_{xy},\qquad
\alpha_z = -20\,\omega_z,
$$

$$
\tau = J\alpha + \omega\times J\omega .
$$

- 分母取 $\max(c,1)$，避免 $c \to 0$ 時除以 0。
- 偏航只有阻尼，不追任何 $\psi$。
- 模擬時，$\lVert(\omega_x,\omega_y)\rVert > 15$ 且還在加速時，會把加速的分量切掉（`w_lim`）。這不是公式，待拿掉。

### 5.6 結構總結

- $p$ 這一半：用第 0 到 3 階，輸出第 4 階。第 3 階要靠 $c,\dot c$ 兩個積分器才湊得出來。
- $\psi$ 這一半：沒有寫，只有阻尼。
