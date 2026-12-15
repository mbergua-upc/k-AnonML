"""
Inspect sensitive-value distributions in anonymized equivalence classes.

Examples (from the repository root):
    python analyze_anonymized_tables.py --dataset mgm --path "results_t-closeness\\mgm\\arx_optimal\\anon_tables"
    python analyze_anonymized_tables.py --dataset mgm --path "path\\to\\mgm_anonymized_102_0.csv" --output analysis.txt
    python analyze_anonymized_tables.py --dataset cmc --path "path\\to\\tables" --sensitive method --sensitive religion

Directories are searched recursively for <dataset>_anonymized_<k>_<node>.csv.
Each report includes all classes by default; --max-classes limits the detail.
The global distribution and all class statistics include every row in the table.
"""

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from l_diversity_entropy import QI_INDEX


ROOT = Path(__file__).resolve().parent
TARGETS = {
    "adult": "salary-class",
    "cahousing": "ocean_proximity",
    "cmc": "method",
    "mgm": "severity",
}


def find_tables(path, dataset):
    pattern = re.compile(rf"{re.escape(dataset)}_anonymized_(\d+)_(\d+)\.csv")
    if path.is_file():
        if not pattern.fullmatch(path.name):
            raise ValueError(f"El archivo no es una tabla anonimizada de {dataset}: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"No existe la carpeta o el archivo: {path}")
    tables = sorted(p for p in path.rglob(f"{dataset}_anonymized_*.csv")
                    if p.is_file() and pattern.fullmatch(p.name))
    if not tables:
        raise ValueError(f"No se encontraron tablas anonimizadas de {dataset} en {path}")
    return tables


def qi_names(dataset):
    original = ROOT / "datasets" / dataset / f"{dataset}.csv"
    with original.open(encoding="utf-8-sig", newline="") as file:
        header = next(csv.reader(file, delimiter=";"))
    return [header[index] for index in QI_INDEX[dataset]]


def read_table(path, qi, sensitive):
    classes = defaultdict(lambda: {name: Counter() for name in sensitive})
    totals = {name: Counter() for name in sensitive}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter=";")
        if not reader.fieldnames:
            raise ValueError(f"Tabla sin cabecera: {path}")
        missing = set(qi + sensitive) - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: faltan columnas: {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, start=2):
            if None in row or any(row[name] is None for name in qi + sensitive):
                raise ValueError(f"{path}: numero incorrecto de columnas en la linea {line}")
            key = tuple(row[name] for name in qi)
            for name in sensitive:
                value = row[name]
                classes[key][name][value] += 1
                totals[name][value] += 1
    if not classes:
        raise ValueError(f"Tabla sin registros: {path}")
    return classes, totals


def distribution(counter):
    total = sum(counter.values())
    return ", ".join(
        f"{value!r}: {count} ({100 * count / total:.1f}%)"
        for value, count in sorted(counter.items())
    )


def distance(counter, overall):
    """Total variation distance between one class and the whole table."""
    class_size = sum(counter.values())
    total = sum(overall.values())
    return sum(
        abs(counter[value] / class_size - overall[value] / total)
        for value in counter.keys() | overall.keys()
    ) / 2


def report(path, dataset, qi, sensitive, max_classes, out):
    classes, totals = read_table(path, qi, sensitive)
    rows = sum(totals[sensitive[0]].values())
    sizes = [sum(counts[sensitive[0]].values()) for counts in classes.values()]
    all_stars = classes.get(("*",) * len(qi))
    print(f"\n{'=' * 80}\nTabla: {path}\nDataset: {dataset}", file=out)
    print(f"Registros: {rows} | Clases de equivalencia: {len(classes)}", file=out)
    print(f"Cuasiidentificadores: {', '.join(qi)}", file=out)
    print(f"Tamano de clase: minimo={min(sizes)}, maximo={max(sizes)}, "
          f"media={rows / len(classes):.2f}", file=out)
    print(f"Clases por tamano: {distribution(Counter(sizes))}", file=out)
    if all_stars:
        n = sum(all_stars[sensitive[0]].values())
        print(f"Registros con todos los cuasiidentificadores '*': {n} ({100*n/rows:.1f}%). "
              "Pueden ser supresiones o una clase completamente generalizada.", file=out)

    for name in sensitive:
        counts = [values[name] for values in classes.values()]
        pure = [count for count in counts if len(count) == 1]
        majority_sum = sum(max(count.values()) for count in counts)
        max_distance = max(distance(count, totals[name]) for count in counts)
        print(f"\nAtributo sensible: {name}", file=out)
        print(f"  Distribucion global: {distribution(totals[name])}", file=out)
        print(f"  Clases con un unico valor: {len(pure)}/{len(classes)} "
              f"({sum(sum(c.values()) for c in pure)}/{rows} registros)", file=out)
        print(f"  Acierto de la mayoria por clase en esta tabla: "
              f"{majority_sum}/{rows} ({100*majority_sum/rows:.1f}%)", file=out)
        print(f"  Distancia maxima clase/global (variacion total): {max_distance:.4f}", file=out)

    print("\nDetalle por clase (ordenado por tamano descendente):", file=out)
    ordered = sorted(classes.items(), key=lambda item: (-sum(item[1][sensitive[0]].values()), item[0]))
    shown = ordered if max_classes is None else ordered[:max_classes]
    for number, (key, values) in enumerate(shown, start=1):
        size = sum(values[sensitive[0]].values())
        print(f"  Clase {number}: {size} registros; "
              + ", ".join(f"{name}={value!r}" for name, value in zip(qi, key)), file=out)
        for name in sensitive:
            count = values[name]
            print(f"    {name}: {distribution(count)} | "
                  f"mayoria={100*max(count.values())/size:.1f}% | "
                  f"distancia global={distance(count, totals[name]):.4f}", file=out)
    if len(shown) < len(ordered):
        print(f"  ... {len(ordered) - len(shown)} clases omitidas por --max-classes.", file=out)
    print("\nLa mayoria por clase describe esta tabla completa, no una evaluacion "
          "train/test ni una prediccion real. La distancia usa la distribucion de esta "
          "tabla, incluidos todos sus registros; no certifica t-closeness.", file=out)


def main():
    parser = argparse.ArgumentParser(description="Analiza las clases de tablas anonimizadas.")
    parser.add_argument("--dataset", required=True, choices=TARGETS)
    parser.add_argument("--path", required=True, type=Path,
                        help="Tabla CSV o carpeta donde buscar tablas recursivamente")
    parser.add_argument("--sensitive", action="append",
                        help="Atributo sensible; se puede repetir (por defecto, la variable objetivo)")
    parser.add_argument("--max-classes", type=int, default=None,
                        help="Numero maximo de clases detalladas por tabla (por defecto, todas)")
    parser.add_argument("--output", type=Path, help="Guardar el informe de texto en este archivo")
    args = parser.parse_args()
    if args.max_classes is not None and args.max_classes < 1:
        parser.error("--max-classes debe ser mayor que cero")
    sensitive = args.sensitive or [TARGETS[args.dataset]]
    if len(set(sensitive)) != len(sensitive):
        parser.error("No se puede repetir el mismo atributo sensible")
    try:
        tables = find_tables(args.path, args.dataset)
        qi = qi_names(args.dataset)
        if args.output:
            if args.output.resolve() in {path.resolve() for path in tables}:
                parser.error("--output no puede ser una de las tablas de entrada")
            with args.output.open("w", encoding="utf-8", newline="") as out:
                for path in tables:
                    report(path, args.dataset, qi, sensitive, args.max_classes, out)
            print(f"Informe guardado en {args.output} ({len(tables)} tablas)")
        else:
            for path in tables:
                report(path, args.dataset, qi, sensitive, args.max_classes, sys.stdout)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
