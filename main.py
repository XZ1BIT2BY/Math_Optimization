import math
import time
import matplotlib.pyplot as plt
import numpy as np


def make_function(expr: str):
    """
    Из строки expr типа 'x**2 - 10*math.cos(2*math.pi*x) + 10'
    делаем функцию f(x).

    В expr доступны:
    - math (math.sin, math.cos, math.pi, ...)
    - все имена из math напрямую: sin, cos, pi, ...
    - переменная x
    """
    allowed_names = {
        k: v for k, v in math.__dict__.items() if not k.startswith("__")
    }
    allowed_names["math"] = math  # чтобы работало 'math.sin', 'math.pi'
    allowed_names["abs"] = abs

    def f(x):
        # скалярный вызов
        return eval(
            expr,
            {"__builtins__": {}},
            {**allowed_names, "x": x}
        )

    return f


def global_min_search(expr: str, a: float, b: float, eps: float):
    f = make_function(expr)

    start_time = time.perf_counter()

    # Шаг подбираем так, чтобы h <= eps
    n = int(math.ceil((b - a) / eps))
    h = (b - a) / n

    xs = []
    ys = []

    x_min = None
    y_min = None

    for i in range(n + 1):
        x = a + i * h
        y = f(x)
        xs.append(x)
        ys.append(y)

        if y_min is None or y < y_min:
            y_min = y
            x_min = x

    end_time = time.perf_counter()
    elapsed = end_time - start_time
    iterations = len(xs)

    # ---------- ВИЗУАЛИЗАЦИЯ ----------
    # Гладкий график исходной функции
    xs_dense = np.linspace(a, b, 2000)
    ys_dense = np.array([f(float(x)) for x in xs_dense])

    plt.figure(figsize=(10, 6))

    # 1) Исходная функция
    plt.plot(xs_dense, ys_dense, label="f(x)", linewidth=1.5)

    # 2) Ломаная по точкам глобального поиска (вспомогательная функция)
    plt.plot(xs, ys, marker="o", linestyle="-", linewidth=1,
             markersize=3, label="Ломаная (узлы поиска)")

    # 3) Найденный минимум
    plt.scatter([x_min], [y_min], s=60, zorder=5, label="Найденный минимум")
    plt.axvline(x_min, linestyle="--", linewidth=0.8)
    plt.axhline(y_min, linestyle="--", linewidth=0.8)

    x_label = f"{x_min:.3f}".replace(".", ",")
    y_label = f"{y_min:.3f}".replace(".", ",")

    plt.annotate(
        f"x* ≈ {x_label}\nf(x*) ≈ {y_label}",
        xy=(x_min, y_min),
        xytext=(x_min, y_min + (max(ys) - min(ys)) * 0.1),
        arrowprops=dict(arrowstyle="->")
    )

    plt.title("Глобальный поиск минимума на отрезке [{:.2f}, {:.2f}]".format(a, b))
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
    # ---------- КОНЕЦ ВИЗУАЛИЗАЦИИ ----------

    return x_min, y_min, iterations, elapsed


def main():
    print("Глобальный минимум одномерной функции на отрезке [a, b]")
    print("Строка функции задаётся в виде правой части f(x).")
    print("Доступно: модуль math, его функции и константы, и переменная x.")
    print("Пример: x**2 - 10*math.cos(2*math.pi*x) + 10\n")

    expr = input("Введите выражение f(x) = ")
    a = float(input("Введите левую границу a: "))
    b = float(input("Введите правую границу b: "))
    eps = float(input("Введите точность eps (например 0.01): "))

    x_min, y_min, iters, t = global_min_search(expr, a, b, eps)
    
    x_str = f"{x_min:.6f}".replace(".", ",")
    y_str = f"{y_min:.6f}".replace(".", ",")

    print("\nРезультаты:")
    print(f"Приближённый аргумент минимума x* ≈ {x_str}")
    print(f"Приближённое минимальное значение f(x*) ≈ {y_str}")
    print(f"Число итераций (вычислений функции): {iters}")
    print(f"Время расчёта: {t:.6f} сек")


if __name__ == "__main__":
    main()