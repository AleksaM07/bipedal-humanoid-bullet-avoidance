Zaključana glavna ideja

Goal-conditioned natural humanoid locomotion with curriculum-based dynamic projectile avoidance.

Robot:

počinje iz nasumične pozicije i orijentacije;
dobija cilj bilo gde u areni, uključujući iza sebe;
prirodnim hodom ide ka cilju;
zaustavlja se u ciljnoj zoni;
ostaje u zoni određeno vreme;
okreće se ka zadatoj ciljnoj orijentaciji;
zatim dobija novi cilj bez resetovanja;
tokom kretanja izbegava projektile;
pogodak, pad ili nestabilan oporavak predstavljaju neuspeh;
joystick ostaje sekundarni evaluacioni interfejs.

Glavno metodološko pitanje:

Da li pretrenirana prirodna locomotion policy, naknadno fine-tunovana za izbegavanje, bolje očuvava prirodan hod od politike koja istovremeno od početka uči lokomociju i izbegavanje?

Evaluaciono pitanje:

Koja je granica brzine, veličine i vremena-do-kontakta projektila pri kojoj politika i dalje pouzdano izbegava pogodak, ostaje stabilna i nastavlja ka cilju?

ne odmah: latent residual, MoE, CBF i pet dodatnih metoda.


Konačni cilj projekta

Humanoid prirodnim hodom ide ka nasumično postavljenim ciljevima, zaustavlja se i okreće ka zadatoj orijentaciji, dok koristi informacije o dinamičkim pretnjama da anticipatorno izbegava sve brže projektile. Težina zadatka raste kroz automatski curriculum, a završna evaluacija određuje granicu brzine i vremena-do-kontakta pri kojoj politika i dalje uspešno izbegava projektile, ostaje stabilna i nastavlja navigaciju.



Faza 1 — realan master minimum
Cilj

Dobiti pouzdanu, prirodnu goal-conditioned locomotion policy bez projektila.

Robot:

počinje iz nasumične pozicije i yaw orijentacije;
dobija cilj bilo gde u krugu, uključujući iza sebe;
hoda ka cilju;
ulazi u ciljnu zonu;
usporava i zaustavlja se;
okreće se ka nasumično zadatom završnom yaw-u;
ostaje stabilan u zoni 1.5 sekundi;
dobija novi cilj bez resetovanja.
Zašto biram nasumičan završni yaw

Ne treba uvek da gleda ka centru cilja ili smeru kretanja. Nasumičan završni yaw primorava politiku da nauči da:

hoda;
skreće;
zaustavi se;
rotira se u mestu;
stabilno stoji.

To daje znatno kompletniju locomotion bazu za kasnije izbegavanje.

Prirodni hod

Implementira se AMP princip u postojećem JAX/MJX sistemu:

ne prebacuje se projekat na MimicKit;
ne kopira se njihov framework;
koriste se njihove formule, stabilizacioni principi i motion-processing koncepti uz eksplicitne reference;
postojeći direktni BVH tracking ostaje baseline i legacy preset;
AMP postaje novi kandidat za glavnu locomotion policy.

Prvo koristiš postojeću CMU BVH listu:

BVH_walking_animation/tier1_debug_10.txt

Pošto si već imao deset klipova koji su se nasumično uzorkovali, ne uvodimo AMASS dok taj pipeline ne proradi. Kasnije se iz tih deset biraju 3–6 najboljih klipova na osnovu:

validnog retargetinga;
odsustva diskontinuiteta;
prirodne brzine;
stabilne kontaktne sekvence;
kompatibilnosti sa modelom.
Brzina

Curriculum:

0 m/s — stajanje;
0.4–0.8 m/s — spor hod;
0.8–1.4 m/s — normalan hod;
1.4–2.0 m/s — brz hod;
opciono test preko 2.0 m/s.

2 m/s nije garantovana obavezna brzina. Konačna obavezna brzina je najveća pri kojoj:

hod i dalje vizuelno izgleda prirodno;
AMP/style score ne kolabira;
nema očiglednog klizanja;
goal success ostaje stabilan.

Ako se model pri 2 m/s pretvara u polutrčanje ili ružan hod, to se prijavljuje kao granica modela, ne rešava se nasilnim reward shapingom.

Curriculum

Veliki checkpoint stageovi:

AMP stand;
pravolinijski hod;
različite brzine;
turning;
goal-conditioned kretanje;
zaustavljanje + završni yaw;
povezani ciljevi bez resetovanja.

Unutar svakog stagea paralelni envovi imaju sopstveni nivo težine.

Acceptance criteria za prelazak na fazu 2

Faza 1 je završena tek kada policy:

prolazi najmanje 90% jednostavnih ciljnih zadataka;
prolazi najmanje 80% ciljeva iz svih pravaca;
ostaje u ciljnoj zoni 1.5 s;
završni yaw error je ispod definisanog praga;
radi stabilno na najmanje 3 seeda;
nema drastičan pad prirodnosti u odnosu na ravni forward hod;
ne zahteva ERFI ni domain randomization.

Ako ovo ne uspe, master ostaje fokusiran na prirodnu goal-conditioned locomotion i analizu zašto AMP ili model ne generalizuju.

To je i dalje validan završni rad.

Faza 2 — realan projectile-avoidance master
Cilj

Nastaviti trening dobre locomotion policy za anticipatorno izbegavanje jednog projektila.

Ne trenira se ponovo sve od nule.

Upoređuju se:

Baseline A — zajedničko učenje

Goal locomotion i projectile avoidance uvode se rano ili zajedno.

Metoda B — staged fine-tuning
prvo se nauči prirodna locomotion policy;
zatim se uvodi projectile observation;
nastavlja se trening uz projectile curriculum.

To je tvoje osnovno istraživačko pitanje:

Da li staged training bolje čuva prirodan hod i efikasnije uči izbegavanje od zajedničkog učenja svih ciljeva?

Projectile actor input

Za najviše jedan aktivan projektil:

relativna pozicija u heading frameu;
relativna brzina;
poluprečnik;
valid mask;
time-to-closest-approach;
procenjena minimalna udaljenost putanje od uprošćenog body envelopea;
kratka istorija kroz frame stacking.

Ne koristi se raw kamera. Ovo predstavlja idealizovan output hipotetičkog tracker-a.

Curriculum projektila
velika spora sfera;
dolazi spreda;
dugo vreme do potencijalnog kontakta;
cilja torso;
zatim cilja glavu, noge i nasumične delove;
dolazi iz svih pravaca;
smanjuje se vreme do kontakta;
smanjuje se poluprečnik;
povećava se brzina;
uvodi se gravitaciona putanja;
uvode se namerni promašaji.

Oko:

75% realnih pretnji;
25% putanja koje bi promašile bez intervencije.

To sprečava stalno panično skakanje.

Kontakt

Tokom treninga:

svaki projectile–body kontakt završava epizodu;
pad tokom ili neposredno posle reakcije takođe znači neuspeh;
projektil nestaje nakon prvog kontakta ili izlaska iz arene.

Tokom evaluacije pogoci se klasifikuju:

head/neck;
torso/pelvis;
arms;
legs;
feet.

Head-contact rate se posebno prijavljuje, ali nije zaseban damage sistem.

Statičke prepreke

U ovoj fazi najviše:

visoke kutije;
stubovi;
jednostavni prolazi.

Globalni planner dobija savršenu occupancy mapu i daje lokalni waypoint. Locomotion policy ne rešava globalno planiranje.

Preskakanje i saginjanje ispod grede se još ne uvode.

Acceptance criteria za prelazak na fazu 3
prirodan goal walking i dalje radi bez projektila;
politika ne reaguje značajno na većinu bezopasnih putanja;
uspešno izbegava sporije projektile;
nakon izbegavanja nastavlja ka cilju;
staged fine-tuning daje makar jednu jasnu prednost nad joint trainingom:
bolji success;
manje sampleova;
kraće wall-clock vreme;
bolji AMP/naturalness score;
kraći recovery;
rezultat je ponovljiv na najmanje 3 seeda.

Ako ovde staneš, već imaš kompletan master sa mogućim paper angleom.

Faza 3 — konačni maksimalni cilj
Cilj

Prirodna kontinuirana humanoidna navigacija uz emergentno whole-body izbegavanje veoma brzih, uzastopnih i simultanih projektila.

Ovo je ambiciozna završna faza, ne obećanje da mora biti završena.

Arhitektura

Uvode se dve komponente:

Locomotion policy

Zadužena za:

prirodan hod;
goal following;
stajanje;
turning;
recovery.
Evasion residual policy
a
t
	​

=a
t
locomotion
	​

+α
t
	​

Δa
t
evasion
	​


Gde:

osnovna locomotion akcija dolazi iz pretrenirane policy;
residual menja samo ono što je potrebno;
gate α
t
	​

 određuje intenzitet reakcije;
kada nema pretnje, residual treba da bude blizu nule.

Prvo action residual. Tek ako radi, može se pokušati latent residual.

Ne uvodimo MoE odmah.

Ruke

Attached XML već sadrži:

3 shoulder DoF po ruci;
elbow;
2 wrist DoF;
mase, inercije, joint limite i pasivne stiffness/damping parametre.

Ali u actuator sekciji postoje samo abdomen, pelvis i noge — ukupno 18 position actuatora. Ruke trenutno nemaju aktuatore.

Zato se ruke uvode tek ovde:

XML audit;
dodavanje shoulder/elbow actuatora;
wrist ostaje pasivan ili se uvodi kasnije;
normalni arm swing dolazi iz motion priora;
evasion residual dobija veću slobodu za upper body;
kontakt lopte sa rukom i dalje znači pogodak.

Ovo otvara whole-body reakcije:

uvijanje torza;
povlačenje ramena;
spuštanje glave;
saginjanje;
korektivni korak;
pomeranje ruku;
bočni iskorak.
Više projektila

Koriste se K=2 ili najviše K=3 fiksna slota:

sortirani po threat scoreu;
svaki ima position, velocity, radius, time-to-contact i masku;
projektili koji se udaljavaju imaju nizak score;
prvo uzastopni, zatim dva simultana;
tri samo kao stress test.
Ekstremni curriculum
sve kraće vreme do kontakta;
neviđene brzine;
manji projektili;
različiti pravci;
dve istovremene putanje;
promena cilja tokom pretnje;
projektil stiže tokom različitih gait faza;
drugi projektil dolazi pre potpunog recoveryja;
statičke prepreke ograničavaju prostor izbegavanja;
opciono greda za saginjanje;
opciono prepreka koja se mora preskočiti.
Granica sposobnosti

Ne traži se samo najveća brzina.

Automatska evaluacija traži frontier nad:

brzinom;
launch distance;
time-to-contact;
poluprečnikom;
uglom;
ciljanim body regionom;
brojem projektila;
trenutnom gait fazom.

Za svaku kombinaciju meri se success rate.

„Maksimalna brzina“ se definiše kao najveća brzina pri kojoj success rate ostaje iznad unapred definisanog praga, uz:

bez kontakta;
bez pada;
nastavak goal taska;
recovery unutar dozvoljenog vremena.

Može se koristiti bisection search da se granica automatski pronađe.


##########

Tri zvanična scopea
Master-safe
XML/PPO audit;
AMP natural walking;
goal-conditioned navigation;
stop + final yaw + dwell;
connected goals;
efficiency benchmark.
Master-complete

Sve prethodno plus:

STANDING UP i kretanje iz down poza
jedan projektil;
anticipatorni idealized perception;
projectile curriculum;
staged fine-tuning;
joint-training baseline;
capability frontier.
Paper-extension / maksimalni cilj

Sve prethodno plus:

evasion residual;
aktuirane ruke;
upper-body freedom;
dva simultana projektila;
static-obstacle constrained avoidance;
automatic frontier search;
latent residual ili adaptive gate;
detailed naturalness–safety–tracking trade-off.