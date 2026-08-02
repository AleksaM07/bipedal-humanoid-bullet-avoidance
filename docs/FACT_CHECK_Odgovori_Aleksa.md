# Fact-check zapis — Odgovori na tehnička pitanja

Proverena verzija:
`Odgovori_na_tehnicka_pitanja_Aleksa_FACT_CHECKED.docx`

Originalni dokument nije prepisan. Njegova rezervna kopija je:
`Odgovori_na_tehnicka_pitanja_Aleksa_PRE_FACT_CHECK.docx`

## Šta je egzaktno provereno

- MuJoCo model: broj stepeni slobode, broj aktuatora, parametri zglobova,
  `stiffness`, `damping`, kontaktne geometrije, collision maske i eksplicitni
  `exclude` parovi.
- Aktuatori: aktuisani zglobovi, `kp`, `ctrlrange`, `forcerange` i broj akcija.
- Actor–Critic: dimenzije ulaza i izlaza, skriveni slojevi, aktivaciona funkcija
  i Tanh-Normal distribucija.
- Reward: nazivi, težine i način računanja komponenti, detekcija pada,
  foot-slip i imitacija BVH reference.
- Trening: konfiguracija poslednje faze, broj paralelnih okruženja, batch,
  learning rate, dužina epizode, checkpoint i vreme zabeleženo u logu.
- Evaluacija: stvarni lokalni protokol i rezultati najboljeg modela.
- Svaka konkretna vrednost u dokumentu ima punu putanju do izvora i broj
  linije ili XML lokaciju gde je primenljivo.

## Najvažnije ispravke

- Dodati su nedostajući odgovori na pitanja 10 i 12.
- Tvrdnja o „500 test epizoda” nije predstavljena kao izvršen eksperiment:
  trenutni kod koristi 6 scenarija × 2 seed-a, po 500 koraka.
- Razdvojeno je 180M planiranih koraka od 127.795.200 stvarno dostignutih
  koraka u poslednjoj fazi.
- Collision opis sada eksplicitno navodi da je moguć i kontakt sole–sole;
  nije ostavljena netačna tvrdnja da su dozvoljeni isključivo sole–pod parovi.
- Izlaz Actor mreže je preciziran kao 36 parametara distribucije za 18 akcija,
  dok izvršena akcija ostaje vektor dimenzije 18.
- Stiffness, damping i aktuatorski parametri više nisu predstavljeni kao
  fiziološki identifikovane veličine, već kao inženjerski izabrane vrednosti.
- Formule su prelomljene u više redova da ostanu čitljive pri izvozu u PDF.

## Stavke koje zahtevaju ličnu potvrdu autora

- NVIDIA RTX 2060 6 GB nije zabeležena u sačuvanom trening logu. U dokumentu
  je zato jasno označena kao evidencija autora koju treba potvrditi.
- Ukupno približno 389M koraka predstavlja rekonstrukciju direktnog lanca
  resume faza. Egzaktan broj poslednje faze iz loga je 127.795.200.
- Navod da je Berkeley Humanoid bio početna inspiracija jeste u skladu sa
  dostupnim modelom i njegovim dizajnom, ali istorijski redosled odluka ne može
  da se dokaže samo trenutnim stanjem repozitorijuma.

## Tehnička validacija DOCX-a

- Dokument se uspešno ponovo učitava kroz `python-docx`.
- DOCX ZIP struktura prolazi proveru integriteta.
- Redosled pitanja 1–12 je proveren.
- Dokument sadrži 98 pasusa i 10 tabela.
