import numpy as np
import matplotlib.pyplot as plt

# データの範囲
RANGE = 256
# 標準偏差
SIGMA = 20
# データの数
NUM_DATA = 200
NUM_STEP = 100
INTERVAL = 0.1

rng = np.random.default_rng()

# 描画設定
plt.figure(figsize=(6, 6)) # 正方形

# 正解直線の生成
def generate_line():
    truth_slope = rng.uniform(-2, 2)
    truth_intercept = rng.uniform(-20, 20)
    return truth_slope, truth_intercept
    
# 正規分布にしたがうデータを生成
def generate_data():
    # 直線上の点をランダムに取る
    data_x = rng.uniform(-RANGE/2, RANGE/2, NUM_DATA)
    data_y = truth_slope * data_x + truth_intercept

    # 正規分布にしたがうノイズを作成
    noise = np.random.normal(scale=SIGMA, size=(NUM_DATA))
    # print("noise", noise)
    # 直線にノイズを加える
    data_y += noise

    return data_x, data_y

truth_slope, truth_intercept = generate_line()
data_x, data_y = generate_data()
#print("data_x", data_x)
#print("data_y", data_y)


# グラフを更新する関数
def update_plt():
    slope = p[0]
    intercept = p[1]
    # 表示されているグラフを削除する
    plt.clf()

    # データを散布図に
    plt.scatter(data_x, data_y, color='blue', alpha=0.6, label='Data Points')
    # 一次関数の描画
    linear_x = np.array([-RANGE/2, RANGE/2])
    linear_y = linear_x * slope + intercept
    plt.plot(linear_x, linear_y, color='red')
    
    # 見た目の調整
    plt.title("Randomly Plotted")
    plt.xlabel("X")
    plt.ylabel("Y") 
    # 範囲設定
    plt.xlim(-RANGE/2, RANGE/2)
    plt.ylim(-RANGE/2, RANGE/2)
    plt.grid(True)   # グリッド線を表示

    # 表示
    plt.pause(INTERVAL)

def grad_a(p):
    v = data_y -p[1] -p[0]*data_x
    u = p[0]*(data_y -p[1]) + data_x
    return np.dot(v,u)/(NUM_DATA*(1+p[0]**2)**2)

def grad_b(p):
    v = data_y -p[1] -p[0]*data_x
    return np.sum(v)/((1+p[0]**2)*NUM_DATA)

def grad(p):
    grad = np.array([grad_a(p)/10000, grad_b(p)])
    return grad

p = np.array([0.0,-50.0])
update_plt()

for _ in range(NUM_STEP):
    p += grad(p)
    print(grad(p))
    update_plt()

print(p)
print("truth_slope:", truth_slope, ", truth_intercept:", truth_intercept)
