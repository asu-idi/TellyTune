import matplotlib.pyplot as plt
import numpy as np
from utils.utils import log_update


def plot_line(data, title, file, multiple=False):
    """
    Plots line graph(s) with time series data.

    Parameters:
        data: Can be either single line KV-tuple/list or a multi-line list of iteration data (options_files format)
        title (str): The title of the plot.
        file (str): The file path where the plot image will be saved.
        multiple (bool): If True, treats data as multiple iterations. If False, treats as single (keys, values).
    """
    plt.figure(figsize=(12, 6))

    # data = data.as_tuple() if hasattr(data, 'as_tuple') else data
    if not multiple:
        # Single line plot - data should be (keys, values) or [keys, values]
        try:
            data = data.as_tuple() if hasattr(data, 'as_tuple') else data
            keys, values = data
            plt.plot(keys, values, label=title, linestyle='-')
            y_max = max(values) if values else 1
        except Exception as e:
            log_update(f"[PL] Error plotting line graph: {e}", also_print=True)
    else:
        # Multiple lines plot - data should be list of iteration data
        try:
            all_values = []
            for i, iteration in enumerate(data):
                label, keys, values = iteration
                plt.plot(keys, values, label=label, linestyle='-')
                all_values.extend(values)
            y_max = max(all_values) if all_values else 1
        except Exception as e:
            log_update(f"[PL] Error plotting multiple line graph: {e}", also_print=True)

    plt.title(title)
    plt.legend()
    plt.xlabel("Time (sec)")
    plt.ylabel("Throughput (ops/sec)")
    plt.grid(True)
    plt.ylim(0, 1.5 * y_max)

    plt.savefig(file)
    plt.close()


def plot_bar(data, title, file, grouped=False):
    """
    Plots bar chart(s).

    Parameters:
    data: Can be either simple bars (list of values) or grouped bars (2D array where each row is a group of bars)
    title (str): The title of the plot.
    file (str): The file path where the plot image will be saved.
    grouped (bool): If True, creates grouped bars. If False, creates simple bars.

    Returns:
    - None. The plot is saved to the specified file path.
    """
    plt.figure(figsize=(12, 6))
    
    if not grouped:
        # Simple bar chart - data should be list of values
        values = data
        y_limit = 1.5 * max(values)
        
        plt.bar(range(len(values)), values, label=title)
        
        # Add text labels on bars
        for i, value in enumerate(values):
            plt.text(i, value + (y_limit * 0.02), str(value), ha='center', va='bottom')
        
        plt.xlabel("Time (sec)")
        plt.ylim(0, y_limit)
        
    else:
        # Grouped bar chart - data should be 2D array for fine-tuning
        values = data
        y_limit = 1.5 * max([max(x) for x in values])
        iterations = [f"Iteration-{i+1}" for i in range(len(values))]
        finetune_iter = {
            f"Finetune-{i}": [sl[i] for sl in values] for i in range(len(values[0]))
        }

        x = np.arange(len(iterations))
        width = 1 / (len(values[0]) + 1)
        multiplier = int(-(len(values[0]) - 3) / 2)

        for attribute, value in finetune_iter.items():
            offset = width * multiplier
            rects = plt.bar(x + offset, value, width, label=attribute)
            plt.bar_label(rects, padding=3, rotation=70)
            multiplier += 1

        plt.xticks(x + width, iterations)
        plt.ylim(0, y_limit)

    plt.title(title)
    plt.ylabel('Throughput (ops/sec)')
    plt.legend()
    plt.savefig(file)
    plt.close()
