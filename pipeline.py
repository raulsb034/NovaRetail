
from pathlib import Path
from subprocess import run
import sys


def ejecutar_capa(nombre):
    """Ejecuta una capa y detiene el pipeline si falla."""

    archivo = Path("src/novaretail") / f"{nombre}.py"

    if not archivo.exists():
        raise FileNotFoundError(
            f"No existe {archivo}. Falta implementar esta capa."
        )

    print(f"\nIniciando capa {nombre.upper()}...", flush=True)

    run(
        [sys.executable, str(archivo)],
        check=True
    )

    print(f"Capa {nombre.upper()} completada.", flush=True)


def main():
    print("INICIANDO PIPELINE DE NOVARETAIL")

    ejecutar_capa("bronze")
    ejecutar_capa("silver")
    ejecutar_capa("gold")

    print("\nPIPELINE COMPLETADO CORRECTAMENTE")


if __name__ == "__main__":
    main()
