import numpy as np
import matplotlib.pyplot as plt

# データの範囲
RANGE = 128
# 説明変数の数
NUM_EXPLAIN = 4
# 標準偏差
SIGMA = 10
# データの数
NUM_DATA = 1000
# 学習回数
NUM_STEP = 50
# w, b の学習率
ETA_W = 0.0002
ETA_B = 1
# アニメーションの切り替わり時間
INTERVAL = 0.1

rng = np.random.default_rng()

# 描画設定
fig, axes = plt.subplots(1, NUM_EXPLAIN, figsize=(4*NUM_EXPLAIN, 8)) 

# 正解平面の生成
def generate_truth():
    truth_weight = rng.uniform(-1.0, 1.0, NUM_EXPLAIN)
    truth_bias = rng.uniform(-20, 20)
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

# 初期状態を表示する
def show_initial():
    for i in range(NUM_EXPLAIN):
        axes[i].cla()
        axes[i].scatter(explain[i], depend, color='blue', alpha=0.6, label='Data Points')
        axes[i].plot(lx, truth_ly[i], color='cyan')
        axes[i].plot(lx, pred_ly[i], color='red')
        axes[i].set_xlabel(f"X_{i}")
        axes[i].set_xlim(-RANGE, RANGE)
        axes[i].set_ylim(-RANGE*2, RANGE*2)
        axes[i].grid(True)
    axes[0].set_ylabel("Y")
    axes[0].set_title(f"Initial State")
    plt.subplots_adjust(left=0.07, right=0.98, bottom=0.1, top=0.9, hspace=0.05, wspace=0.05)
    plt.pause(INTERVAL*5)

# グラフを更新する関数
def update_plt(step):
    for i in range(NUM_EXPLAIN):
        # 既存の描画内容をクリア
        axes[i].cla()
        # データを散布
        axes[i].scatter(explain[i], depend, color='blue', alpha=0.6, label='Data Points')
        # 正解直線を描画
        axes[i].plot(lx, truth_ly[i], color='cyan')
        # 予測直線を描画
        axes[i].plot(lx, pred_ly[i], color='red')
        # 見た目の調整
        axes[i].set_xlabel(f"X_{i}")
        # 範囲設定
        axes[i].set_xlim(-RANGE, RANGE)
        axes[i].set_ylim(-RANGE*2, RANGE*2)
        axes[i].grid(True)
    # 左端だけラベルを表示
    axes[0].set_ylabel("Y") 
    axes[0].set_title(f"Step: {step}")
    plt.subplots_adjust(left=0.07, right=0.98, bottom=0.1, top=0.9, hspace=0.05, wspace=0.05)
    # 表示
    plt.pause(INTERVAL)

def get_grad_w():
    u = depend - w @ explain - b
    denom = 1 + w @ w
    result = -(denom * u @ explain.T + (u @ u) * w) / (NUM_DATA * denom**2)
    #print("grad_w:", result)
    return result

def get_grad_b():
    u = depend - w @ explain - b
    denom = 1 + w @ w
    result = -np.sum(u) / (NUM_DATA * denom)
    #print("grad_b", result)
    return result

def shift():
    grad_w = get_grad_w()
    grad_b = get_grad_b()
    new_w = w - ETA_W * grad_w
    new_b = b - ETA_B * grad_b
    return new_w, new_b 

truth_weight, truth_bias = generate_truth()
print("truth weight:", truth_weight, ", truth bias:", truth_bias)

explain, depend = generate_data()
print("explain:\n", explain)
print("depend:\n", depend)

lx = np.linspace(-RANGE, RANGE, 9)
# 正解直線
truth_ly = truth_weight[:, np.newaxis] * lx + truth_bias

# パラメータ
w = np.zeros(NUM_EXPLAIN)
b = 0 

# 初期状態の表示
pred_ly = w[:, np.newaxis] * lx + b
show_initial()

for i in range(NUM_STEP):
    print("step:", i+1)
    w, b = shift()
    # 予測直線
    pred_ly = w[:, np.newaxis] * lx + b
    #print("w:", w, ", b:", b)
    update_plt(i+1)
    print("predicted weight:", w, ", predicte bias:", b)

print("truth weight:", truth_weight, ", truth bias:", truth_bias)