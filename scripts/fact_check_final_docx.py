"""Apply verified corrections to the final technical-questions DOCX."""

from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_BREAK
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = PROJECT_ROOT / "docs" / "Odgovori_na_tehnicka_pitanja_Aleksa.docx"
BACKUP_PATH = PROJECT_ROOT / "docs" / "Odgovori_na_tehnicka_pitanja_Aleksa_PRE_FACT_CHECK.docx"
OUTPUT_PATH = PROJECT_ROOT / "docs" / "Odgovori_na_tehnicka_pitanja_Aleksa_FACT_CHECKED.docx"


def find_paragraph(document: Document, prefix: str) -> Paragraph:
    """Return the first paragraph whose text starts with prefix."""
    paragraphs = list(document.paragraphs)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                paragraphs.extend(cell.paragraphs)
    for paragraph in paragraphs:
        if paragraph.text.strip().startswith(prefix):
            return paragraph
    raise ValueError(f"Paragraph not found: {prefix!r}")


def replace_paragraph(document: Document, prefix: str, text: str) -> None:
    """Replace a paragraph while preserving its paragraph style."""
    paragraph = find_paragraph(document, prefix)
    paragraph.clear()
    paragraph.add_run(text)


def insert_paragraph_before(
    anchor: Paragraph,
    text: str = "",
    style: str | None = None,
) -> Paragraph:
    """Insert a paragraph directly before anchor."""
    element = OxmlElement("w:p")
    anchor._p.addprevious(element)
    paragraph = Paragraph(element, anchor._parent)
    if style is not None:
        paragraph.style = style
    if text:
        paragraph.add_run(text)
    return paragraph


def insert_table_before(document: Document, anchor: Paragraph, rows: list[list[str]]) -> None:
    """Create a table and move it directly before anchor."""
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table"
    for row_index, row in enumerate(rows):
        for column_index, value in enumerate(row):
            table.cell(row_index, column_index).text = value
    anchor._p.addprevious(table._tbl)


def append_heading(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(text, style="Heading 2")
    paragraph.paragraph_format.keep_with_next = True


def main() -> None:
    """Create a backed-up, fact-checked Word document."""
    if not BACKUP_PATH.exists():
        shutil.copy2(SOURCE_PATH, BACKUP_PATH)

    document = Document(SOURCE_PATH)

    replacements = {
        "Vrednosti sam zatim": (
            "Vrednosti sam zatim podešavao iterativno. One nisu dobijene "
            "merenjem konkretnog čoveka niti biomehaničkom identifikacijom, već "
            "su inženjerski izabrane uz pomoć referentnih modela, AI asistencije "
            "i probnih treninga. Zbog toga ih predstavljam kao praktičan izbor "
            "za stabilan RL trening, a ne kao fiziološki identifikovane konstante."
        ),
        "Ove vrednosti su delovale": (
            "Ove vrednosti su u treningu dale prihvatljiv kompromis: trup je bio "
            "dovoljno stabilan, dok su noge ostale dovoljno pokretljive za hod."
        ),
        "Collision filter sam": (
            "Collision filter sam uveo prvenstveno zbog brzine i stabilnosti "
            "treninga. Za osnovno učenje hoda najvažniji je kontakt stopalo–pod, "
            "dok bi dodatne samokolizije povećale broj kontaktnih parova i "
            "usporile paralelnu MJX simulaciju."
        ),
        "Aktivni su samo": (
            "Za zadatak su relevantni kontakti left_foot_sole–floor i "
            "right_foot_sole–floor. Po collision maskama moguć je i sole–sole "
            "kontakt, jer nije posebno isključen. Ovakav model nije maksimalno "
            "realističan, ali je razuman kompromis između brzine treninga i "
            "realističnog oslonca stopala."
        ),
        "Dodao sam 18 position": (
            "Dodao sam 18 MuJoCo position servo aktuatora, tako da RL akcija "
            "zadaje ciljni ugao, a ne direktan moment. Parametri nisu "
            "biomehanički identifikovani; izabrani su kao inženjerske vrednosti "
            "koje daju ograničen i dovoljno snažan servo za stabilan trening."
        ),
        "Ruke nisu kinematički": (
            "Ruke nisu kinematički zamrznute: nisu aktuisane i nisu deo action "
            "prostora, ali se pasivno pomeraju pod dejstvom dinamike. Opruge i "
            "prigušenje ih vraćaju ka neutralnoj pozi. Root i glava takođe nisu "
            "direktno aktuisani."
        ),
        "Loguru je genijalan": (
            "čitljivo logovanje toka treninga, evaluacionih metrika i grešaka"
        ),
        "Ja vise volim UV": (
            "upravljanje Python okruženjem i zaključavanje verzija zavisnosti"
        ),
        "Mreža: 116": (
            "Mreža je 116 → 512 → 256 → 128 → 36, sa SiLU aktivacijama. "
            "Skriveni slojevi su definisani u config.py:605–607. Projekat ne "
            "prosleđuje distribution_type, pa instalirana Brax PPO implementacija "
            "koristi svoj podrazumevani tanh_normal. Zato Actor vraća 36 "
            "parametara: 18 srednjih vrednosti i 18 parametara rasipanja, iz "
            "kojih se dobijaju 18 akcija ograničenih na [-1,1]."
        ),
        "Mreža 543": (
            "Critic mreža je 543 → 512 → 256 → 128 → 1, sa SiLU aktivacijama "
            "(config.py:606–607). Poslednji izlaz je skalarna procena vrednosti "
            "stanja V(s)."
        ),
        "reward = ograniči": (
            "reward = ograniči(\n"
            "    0.05\n"
            "    + 1.50 · tracking + 1.00 · progress\n"
            "    + 0.30 · upright + 0.10 · head_up\n"
            "    + 0.60 · height + 0.02 · pose + gait\n"
            "    + 0.35 · BVH_pose + 0.15 · BVH_velocity\n"
            "    - stuck - 0.01 · suma(akcija²)\n"
            "    - 0.005 · suma((akcija[t] - akcija[t-1])²)\n"
            "    - trunk_cost - contact_cost - slip_cost\n"
            "    - 2.00 · swing_drag - 1.50 · clearance_deficit\n"
            "    - 20.0 · low_height - 0.75 · overspeed - idle_motion\n"
            "    - 0.05 · vertikalna_brzina²\n"
            "    - 0.02 · (ugaona_brzina_x² + ugaona_brzina_z²),\n"
            "    minimum=-5, maximum=3\n"
            ")\n"
            "ako je model pao: reward = -25"
        ),
        "Kazna za klizanje": (
            "Kazna za klizanje računa se za oba stopala. Za svako stopalo uzima "
            "se horizontalna brzina procenjena iz promene položaja sole "
            "geometrije. Brzine do 0,03 m/s se zanemaruju, a deo iznad praga se "
            "kvadrira. Stopalo doprinosi kazni samo kada postoji stvaran "
            "sole–floor kontakt (biomechanics_env.py:1306–1330)."
        ),
    }
    for prefix, text in replacements.items():
        replace_paragraph(document, prefix, text)

    question_11 = find_paragraph(document, "11. Najvažnije")
    insert_paragraph_before(
        question_11,
        "10. Kako je izgledao trening?",
        style="Heading 2",
    )
    insert_paragraph_before(
        question_11,
        (
            "Trening nije bio jedan run od početka do kraja, već više faza i "
            "nastavaka prethodnih checkpoint-a. Brojevi u tabeli potiču iz "
            "lokalnog loga najboljeg eksperimenta; nisu hardkodovani u programu."
        ),
        style="Body Text",
    )
    training_rows = [
        ["Stavka", "Vrednost", "Izvor"],
        ["Paralelni training env-ovi", "512", "lokalni log; CLI u train.py"],
        ["Paralelni eval env-ovi", "16", "lokalni log; CLI u train.py"],
        ["Dužina epizode", "500 koraka = 10 s", "lokalni log; dt u config.py:548"],
        ["Plan završne faze", "180.000.000", "lokalni log"],
        ["Najbolji završni checkpoint", "127.795.200", "lokalni log"],
        ["Vreme do tog checkpoint-a", "oko 35 h 41 min", "lokalni log"],
        ["Batch size", "256", "lokalni log"],
        ["Learning rate", "3e-4", "lokalni log; config.py:591"],
        ["Hardver", "NVIDIA RTX 2060, 6 GB", "evidencija autora — potvrditi"],
    ]
    insert_table_before(document, question_11, training_rows)
    insert_paragraph_before(
        question_11,
        (
            "Faze su bile: (1) BVH forward bootstrap bez ERFI/DR; "
            "(2) forward trening do 53.739.520; (3) prelazak na puni joystick; "
            "(4) nastavci bez ERFI/DR do nominalnog checkpoint-a 87.040.000; "
            "(5) robustifikacija pomoću ERFI/RAO i domain randomization-a do "
            "127.795.200."
        ),
        style="Body Text",
    )
    insert_paragraph_before(
        question_11,
        (
            "Brax pri svakom nastavku vodi lokalni brojač. Zato 127,8 M označava "
            "samo završnu fazu. Zbir direktnog resume lanca je približno 389 M "
            "koraka, ali je to rekonstruisana, a ne jedan logovan broj."
        ),
        style="Body Text",
    )
    insert_paragraph_before(
        question_11,
        (
            "Kod: PPO konfiguracija train.py:346–366; resume train.py:426–475; "
            "pokretanje treninga train.py:503–552."
        ),
        style="Body Text",
    )

    document.add_paragraph(
        (
            "Postojeći evaluacioni protokol nije imao 500 nezavisnih epizoda. "
            "Korišćeno je šest scenarija (walking_analysis.py:55–62), dva seed-a "
            "(walking_analysis.py:1286) i 500 koraka po trial-u "
            "(walking_analysis.py:1287): ukupno 12 trial-ova i 6.000 koraka. "
            "Ako se zahteva 500 epizoda sa limitom 10 s, taj eksperiment tek "
            "treba posebno pokrenuti."
        ),
        style="Body Text",
    )
    eval_rows = [
        ["Metrika najboljeg modela", "Vrednost", "Izvor"],
        [
            "Fall rate / 1000 koraka",
            "0",
            "analysis_outputs/notebook_in_distribution_leaderboard.csv",
        ],
        [
            "Survival fraction",
            "1,0",
            "analysis_outputs/notebook_in_distribution_leaderboard.csv",
        ],
        [
            "Tracking RMSE",
            "0,1618",
            "analysis_outputs/notebook_in_distribution_leaderboard.csv",
        ],
        [
            "Mean torso up",
            "0,9416",
            "analysis_outputs/notebook_in_distribution_leaderboard.csv",
        ],
        [
            "Composite score",
            "0,7490",
            "analysis_outputs/notebook_in_distribution_leaderboard.csv",
        ],
    ]
    eval_table = document.add_table(rows=len(eval_rows), cols=3)
    eval_table.style = "Table"
    for row_index, row in enumerate(eval_rows):
        for column_index, value in enumerate(row):
            eval_table.cell(row_index, column_index).text = value

    append_heading(document, "12. Put do najboljeg modela")
    summary_steps = [
        "Krenuo sam od generisanog modela muškarca visine 1,80 m i mase 75 kg.",
        (
            "Podesio sam damping/stiffness, timestep, collision filter i kontakt "
            "stopala da bi model bio stabilan i dovoljno brz za RL trening."
        ),
        (
            "Dodao sam 18 position aktuatora; root, glava i ruke nisu direktno "
            "aktuisani."
        ),
        (
            "Definisao sam asymmetric Actor–Critic: Actor ima 116, a Critic 543 "
            "ulaza."
        ),
        (
            "Reward sam razvijao od tracking/alive osnove do stabilnosti, ritma, "
            "kontaktnih kazni i BVH imitacije."
        ),
        "Prvo sam trenirao jednostavniji zadatak hoda unapred.",
        (
            "Politiku sam zatim preneo na puni joystick profil i trenirao bez "
            "perturbacija do checkpoint-a 87.040.000."
        ),
        (
            "Na kraju sam dodao ERFI/RAO i domain randomization. Najbolji finalni "
            "checkpoint je 127.795.200, posle oko 35 h 41 min završne faze."
        ),
    ]
    for index, step in enumerate(summary_steps, start=1):
        document.add_paragraph(f"{index}. {step}", style="Body Text")
    document.add_paragraph(
        (
            "Kod: biomechanics_model.py; biomechanics_env.py; bvh_reference.py; "
            "train.py; walking_analysis.py."
        ),
        style="Body Text",
    )

    document.save(OUTPUT_PATH)
    print(f"backup={BACKUP_PATH}")
    print(f"output={OUTPUT_PATH}")


if __name__ == "__main__":
    main()
