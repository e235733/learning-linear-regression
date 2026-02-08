import numpy as np
import matplotlib.pyplot as plt

# データの範囲
RANGE = 128
# 標準偏差
SIGMA = 20
# データの数
NUM_DATA = 100
NUM_STEP = 50
INTERVAL = 0.01

# 説明変数の数
NUM_EXPLAIN = 2

ETA_W = 0.0002
ETA_B = 1

rng = np.random.default_rng()

fig = plt.figure(figsize=(6, 6))
ax = fig.add_subplot(111, projection="3d")

# 正解平面の生成
def generate_surf():
    truth_weight = rng.uniform(-1.0, 1.0, NUM_EXPLAIN)
    truth_bias = rng.uniform(-50, 50)
    return truth_weight, truth_bias
    
# 正規分布にしたがうデータを生成
def generate_data():
    # 平面上の点をランダムに取る
    explain = rng.uniform(-RANGE, RANGE, size=(NUM_EXPLAIN, NUM_DATA))
    depend = np.dot(truth_weight, explain) + truth_bias

    # 正規分布にしたがうノイズを作成
    noise = np.random.normal(scale=SIGMA, size=(NUM_DATA))
    #print("noise", noise)
    # 直線にノイズを加える
    depend += noise

    return explain, depend

# グラフを更新する関数
def update_plt(step):
    ax.cla()
    # 点の散布
    ax.scatter(explain[0], explain[1], depend, color='blue', alpha=0.6, label='Data Points')
    # 正解平面の描画
    ax.plot_surface(x_surf[0], x_surf[1], truth_surf, color='cyan', alpha=0.3)
    # 予測平面の描画
    ax.plot_surface(x_surf[0], x_surf[1], pred_surf, color='red', alpha=0.5)
    # 見た目の設定
    ax.set_title(f"Step {step}: w={w_para[0]:.2f}, {w_para[1]:.2f}")
    ax.set_xlabel('x_1')
    ax.set_ylabel('x_2')
    ax.set_zlabel('y')
    ax.set_xlim(-RANGE, RANGE)
    ax.set_ylim(-RANGE, RANGE)
    ax.set_zlim(-RANGE, RANGE)
    # 角度の変更
    ax.view_init(elev=20, azim=30 + step) 

    plt.pause(INTERVAL)

def grad_w():
    u = depend - w_para @ explain - b_para
    denom = 1 + w_para @ w_para
    result = -(denom * u @ explain.T + (u @ u) * w_para) / (NUM_DATA * denom**2)
    print("grad_w:", result)
    return result

def grad_b():
    u = depend - w_para @ explain - b_para
    denom = 1 + w_para @ w_para
    result = -np.sum(u) / (NUM_DATA * denom)
    print("grad_b", result)
    return result

def shift():
    new_w = w_para - ETA_W * grad_w()
    new_b = b_para - ETA_B * grad_b()
    return new_w, new_b 

truth_weight, truth_bias = generate_surf()
print("truth weight:", truth_weight, ", truth bias:", truth_bias)

explain, depend = generate_data()
print("explain:\n", explain)
print("depend:\n", depend)

x_surf = np.meshgrid(np.linspace(-RANGE, RANGE, 16), np.linspace(-RANGE, RANGE, 16))
truth_surf =  x_surf[0] * truth_weight[0] + x_surf[1] * truth_weight[1] + truth_bias

#パラメータの設定
w_para = np.array([1.0,-0.5]) #傾き
b_para = 20 #切片

# 予測平面
pred_surf = x_surf[0] * w_para[0] + x_surf[1] * w_para[1] + b_para

for i in range(NUM_STEP):
    w_para, b_para = shift()
    #print("w_para:", w_para, ", b_para:", b_para)
    pred_surf = x_surf[0] * w_para[0] + x_surf[1] * w_para[1] + b_para
    
    update_plt(i)

print("predicted weight:", w_para, ", predicte bias:", b_para)
print("truth weight:", truth_weight, ", truth bias:", truth_bias)