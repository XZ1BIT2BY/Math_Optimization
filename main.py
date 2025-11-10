import numpy as math
import matplotlib.pyplot as plt
import time

# Функция парсинга пользовательского ввода
def parse_function(func_str):

    def f(x):
        env = {
            "x": x,
            "np": math,
            "math": math,
            "sin": math.sin,
            "cos": math.cos,
            "exp": math.exp,
            "pi": math.pi,
            "abs": math.abs,  # чтобы можно было писать abs(x)
        }
        return eval(func_str, {}, env)
    return f


# Автоматическая оценка константы Липшица
def estimate_lipschitz(f, a, b, n_points=1000):
    """
    Konstanta :
    L ≈ max(|f(x_i) - f(x_{i-1})| / |x_i - x_{i-1}|) по равномерной сетке
    """
    xs = math.linspace(a, b, n_points)
    ys = [f(x) for x in xs]
    diffs = math.abs(math.diff(ys)) / math.diff(xs)
    L_est = math.max(diffs)
    return L_est


# Метод ломаных (типа Пиявский)
def broken_line_method(func, a, b, L=None, eps=0.01, max_iter=1000):
    start_time = time.time()

    # Если L не задан — оцениваем автоматически
    if L is None:
        L = estimate_lipschitz(func, a, b) * 1.05
        print(f"konstanta L ≈ {L:.4f}")

    X = [a, b]
    Y = [func(a), func(b)]
    iterations = 0

    while True:
        iterations += 1
        R = []
        for i in range(len(X) - 1):
            xi, xj = X[i], X[i + 1]
            yi, yj = Y[i], Y[i + 1]
            # точка максимума нижней оценки на отрезке [xi, xj]
            x_mid = 0.5 * (xi + xj) - 0.5 * (yj - yi) / L
            # нижняя оценка на этом сегменте
            m_val = 0.5 * (yi + yj) - (L / 2) * (xj - xi)
            R.append((x_mid, m_val, xi, xj))

        # минимальная нижняя оценка
        x_next, m_next, seg_left, seg_right = min(R, key=lambda t: t[1])
        y_next = func(x_next)

        X.append(x_next)
        Y.append(y_next)
        # сортируем узлы
        X, Y = map(list, zip(*sorted(zip(X, Y))))

        # обновлённые оценки
        f_best = min(Y)
        m_min = min(r[1] for r in R)

        # критерий остановки: разница между верхней и нижней оценкой <= eps
        if f_best - m_min <= eps or iterations >= max_iter:
            break

    total_time = time.time() - start_time
    xmin = X[math.argmin(Y)]
    fmin = min(Y)

    return {
        "x_min": xmin,
        "f_min": fmin,
        "iterations": iterations,
        "time": total_time,
        "X": math.array(X),
        "Y": math.array(Y),
        "L": L
    }


def main():
    print("Глобальный поиск минимума методом ломаных")
    print("Функция задаётся строкой. Доступно: x, np, sin, cos, exp, pi, abs.")
    print('Пример функции Экли: -20*math.exp(-0.2*abs(x)) - math.exp(math.cos(2*math.pi*x)) + math.e + 20')

    func_str = input("Введите выражение f(x) = ")

    a = float(input("Введите левую границу a: "))
    b = float(input("Введите правую границу b: "))
    eps = float(input("Введите точность eps (например 0.01): "))

    # Если пользователь ввёл границы наоборот — поменяем
    if a > b:
        a, b = b, a

    f = parse_function(func_str)
    result = broken_line_method(f, a, b, L=None, eps=eps)

    # Визуализация
    x_vals = math.linspace(a, b, 1000)
    y_vals = [f(x) for x in x_vals]

    plt.figure(figsize=(10, 6))
    plt.plot(x_vals, y_vals, label=f"f(x) = {func_str}", color="skyblue")
    plt.plot(result["X"], result["Y"], 'ro--', label="Точки ломаной", alpha=0.8)
    plt.scatter(result["x_min"], result["f_min"], color="blue", s=100, label="Найденный минимум")
    plt.title("Метод ломаных")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.grid(True)

    plt.text(
        a + 0.1 * (b - a),
        min(y_vals) + 0.1 * (max(y_vals) - min(y_vals)),
        f"L ≈ {result['L']:.3f}\neps = {eps}\nитерации = {result['iterations']}",
        fontsize=10,
        bbox=dict(facecolor='white', alpha=0.7)
    )

    plt.show()

    # Красивый вывод x и f(x) с запятой и тремя знаками
    x_min = result['x_min']
    f_min = result['f_min']
    x_str = f"{x_min:.3f}".replace(".", ",")
    y_str = f"{f_min:.3f}".replace(".", ",")

    print(f"\nРезультат:")
    print(f"f(x) = {func_str}")
    print(f"x = {x_str}, f(x) = {y_str}")
    print(f"L ≈ {result['L']:.4f}")
    print(f"Кол-во итераций: {result['iterations']}")
    print(f"Время: {result['time']:.4f} сек.")


if __name__ == "__main__":
    main()
