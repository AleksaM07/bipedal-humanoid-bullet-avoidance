# Introduction

## Uvod

Hodanje je na prvi pogled svakodnevno i jednostavno ponasanje, ali je za
roboticki sistem i dalje jedan od tezih problema upravljanja. Kod dvonoznog
robota nije dovoljno samo pomerati zglobove po unapred zadatoj putanji. Robot
mora istovremeno da odrzava ravnotezu, prati zeljeni pravac kretanja, reaguje
na promene komande, podnosi kontakt sa podlogom i izbegne pad. Problem postaje
jos tezi kada se od robota ocekuje da se ne krece samo pravolinijski, vec da
prati komande zadate preko joystick-a, odnosno da menja brzinu i smer u toku
kretanja.

Klasicni pristupi upravljanju cesto se oslanjaju na eksplicitno modelovanje
dinamike, planiranje koraka i rucno projektovane kontrolere. Takvi sistemi mogu
da budu vrlo uspesni kada su uslovi dobro poznati, ali postaju komplikovani kada
treba pokriti veliki broj situacija. Za svaku novu vrstu terena, promenu brzine
ili drugaciji stil hoda potrebno je dodati nova pravila, nove uslove ili novu
logiku za stabilizaciju. Zbog toga je u poslednjih nekoliko godina duboko
ucenje potkrepljivanjem postalo jedan od glavnih pravaca za ucenje lokomocije u
simulaciji. Umesto da se svaki detalj pokreta rucno programira, agent kroz
interakciju sa okruzenjem uci politiku koja direktno povezuje observacije sa
akcijama.

Ipak, ni reinforcement learning sam po sebi ne resava problem automatski. Ako je
reward previse jednostavan, agent moze da pronadje pokret koji funkcionalno
dobija nagradu, ali izgleda neprirodno ili koristi nestabilne strategije. Ako je
reward previse detaljan, onda se veliki deo posla ponovo svodi na rucno
projektovanje: treba odluciti koliko vredi pracenje brzine, koliko kazniti
momente u zglobovima, kako nagraditi kontakt stopala, kako detektovati pad i da
li treba posebno definisati fazu hoda. Zbog toga je vazno razumeti kako su
prethodni radovi balansirali izmedju jednostavnog task reward-a, imitacije
ljudskog pokreta i stabilnog treninga.

Jedan pravac razvoja je hijerarhijsko upravljanje. U radu DeepLoco hodanje je
podeljeno na dva nivoa: low-level controller odrzava balans i realizuje korake,
dok high-level controller bira gde treba postaviti naredne korake i kako okrenuti
telo [DeepLoco]. Ovakva podela je korisna jer odvaja problem motorike od problema
navigacije. Za ovaj rad to je posebno zanimljivo, jer se slicna ideja prirodno
pojavljuje kod joystick upravljanja: jedna komponenta moze da bude zaduzena za
samu realizaciju hoda, dok druga tumaci komandu korisnika i pretvara je u zeljeno
kretanje. Mana takvog pristupa je sto low-level controller mora vec imati dovoljno
bogat skup ponasanja. Ako zna samo hodanje i skretanje, ali ne zna zaustavljanje,
oporavak od pada ili naglu promenu pravca, onda i high-level politika ostaje
ogranicena.

Drugi pravac je ucenje iz bogatog i raznovrsnog okruzenja. DeepMind-ov rad
Emergence of Locomotion Behaviours pokazuje da agent moze da nauci trcanje,
skakanje, penjanje, cucanje i zaobilazenje prepreka bez posebnog reward-a za
svako od tih ponasanja [Emergence]. Umesto toga, environment je napravljen tako
da su razlicita ponasanja korisna za napredovanje kroz stazu. Ova ideja je vazna
jer pokazuje da se deo kompleksnosti moze prebaciti sa rucnog reward engineering-a
na dizajn okruzenja i curriculum-a. Za moj problem to znaci da nije nuzno unapred
definisati svaku mogucu situaciju kroz poseban clan reward-a. Dovoljno dobro
napravljena distribucija komandi, terena i perturbacija moze sama da natera
politiku da razvije korisnije i robustnije strategije.

Treca grupa radova koristi referentne pokrete iz motion capture podataka.
DeepMimic pokazuje da se pomocu PPO algoritma i referentnih animacija mogu nauciti
fizicki uverljivi pokreti kao sto su hodanje, trcanje, skokovi i razlicite
atletske vestine [DeepMimic]. U tom pristupu agent ne uci pokret potpuno od nule,
vec dobija nagradu za slicnost sa referentnim motion clip-om. To pomaze da
rezultat izgleda prirodnije, ali uvodi i ogranicenje: potrebno je odabrati koji
clip i koju fazu pokreta agent trenutno treba da prati. Phase variable je zato
vazan deo DeepMimic pristupa, jer sinhronizuje politiku sa referentnim ciklusom.
Za joystick hodanje ovo moze biti problem, jer komanda korisnika nije uvek lepo
uskadjena sa jednom unapred definisanom sekvencom hoda. Robot treba da menja
pravac, brzinu i ritam, a strogo pracenje jednog gait cycle-a moze da ga ogranicava.

Savremeniji radovi zato sve cesce koriste motion prior umesto direktnog
frame-by-frame tracking-a. AMP uvodi adversarial motion prior koji ne poredi
trenutnu pozu sa jednim tacnim referentnim frame-om, vec ocenjuje da li tranzicija
stanja izgleda kao da dolazi iz motion dataseta [AMP]. Na taj nacin task reward
moze da govori sta agent treba da uradi, na primer da prati zadatu brzinu, dok
style reward govori kako pokret treba da izgleda. Ovo je za joystick politiku
veoma prirodna podela. Komanda preko joystick-a definise cilj kretanja, a motion
prior moze da sluzi kao meko ogranicenje koje sprecava da agent pronadje
funkcionalan, ali neprirodan hod. Prednost AMP-a je sto ne zahteva eksplicitnu
fazu hoda ni izbor konkretnog motion clip-a. Mana je sto je adversarial trening
nestabilniji i sto kvalitet politike mnogo zavisi od kvaliteta i raznovrsnosti
motion dataseta.

ASE ide jos korak dalje i pokusava da nauci reusable latentni prostor skillova
[ASE]. Umesto jedne politike koja resava jedan task, prvo se uci low-level
controller koji kroz latentni vektor moze da proizvede razlicita ponasanja. Posle
toga high-level politika bira latentni skill koji je koristan za konkretan zadatak.
Ovo je vrlo mocna ideja za buduci razvoj joystick kontrole: korisnikova komanda
ne bi morala direktno da odredjuje sve zglobove, vec bi politika mogla da bira
izmedju naucenih nacina kretanja, skretanja, ubrzavanja i oporavka. Ipak, ASE je
znatno kompleksniji od obicnog PPO pristupa, jer ukljucuje discriminator, encoder,
latentni prostor i dodatni task-specific trening. Za manji projekat ili prvu
verziju sistema, takva kompleksnost moze biti previse velika u odnosu na korist.

Veliki prakticni pomak u ovoj oblasti dosao je sa masovno paralelnom simulacijom.
Rad Learning to Walk in Minutes pokazuje da se legged locomotion politika moze
istrenirati za nekoliko minuta kada se hiljade robota simuliraju paralelno na GPU-u
[LearningToWalk]. Umesto sporog ciklusa u kome CPU racuna simulaciju, reward i
observacije, a GPU samo azurira neuronsku mrezu, savremeni pristupi pokusavaju da
sto veci deo procesa prebace na GPU. To je posebno bitno za reinforcement learning,
jer kvalitet politike direktno zavisi od broja prikupljenih interakcija sa
okruzenjem. U kontekstu MuJoCo-a, ovo je razlog zasto su GPU implementacije kao
MJX zanimljive: one omogucavaju da se ista osnovna fizicka formulacija koristi u
mnogo paralelnijem rezimu treninga.

Najnoviji radovi pokazuju da se lokomocija moze direktno povezati i sa percepcijom.
Hiking in the Wild koristi raw depth image i proprioception kao ulaz u politiku,
bez eksplicitne elevation mape, spoljne lokalizacije i posebnog planera [Hiking].
Agent direktno uci kako da koristi dubinsku sliku, stanje tela i komande za
kretanje preko razlicitih terena. Posebno zanimljiv deo tog rada je kaznjavanje
losih kontakata stopala sa ivicama, jer time agent uci da postavi celo stopalo na
stabilnu povrsinu, a ne samo deo stopala na ivicu prepreke. To je relevantno i za
ovaj rad, jer problemi kontakta, klizanja i pogresnih oslonaca cesto odredjuju da
li dvonozni hod izgleda stabilno ili se raspada posle nekoliko koraka.

Ovaj rad se nadovezuje na te ideje, ali sa fokusom na praktican problem ucenja
politike za dvonozno kretanje upravljano joystick komandom. Cilj nije samo da
agent hoda unapred, vec da nauci vezu izmedju zadate komande i fizicki stabilnog
pokreta. Drugim recima, politika treba da pretvori komandu brzine i smera u
akcije zglobova koje omogucavaju kretanje, promenu pravca i odrzavanje ravnoteze.
U radu se zato posmatra kombinacija vise bitnih odluka: da li akcije treba da
budu direktni momenti ili ciljane pozicije zglobova preko PD kontrolera, kako
definisati observacije, kako konstruisati reward za pracenje komande i stabilnost,
i koliko referentni motion podaci mogu da pomognu bez previse ogranicavanja
politike.

Polazna pretpostavka je da position control preko PD kontrolera predstavlja dobar
kompromis za ovaj problem. Vise analiziranih radova koristi politiku koja
outputuje ciljane pozicije ili rotacije zglobova, dok PD kontroler te ciljeve
pretvara u momente. Takav pristup smanjuje tezinu zadatka za samu neuronsku mrezu,
jer politika ne mora direktno da proizvodi sirove torques u svakom trenutku.
Istovremeno, i dalje ostaje dovoljno fleksibilna da nauci razlicite nacine hoda.
Za joystick upravljanje to je korisno jer agent mora stalno da prilagodjava
korake promenljivoj komandi, a ne samo da reprodukuje unapred poznatu animaciju.

Glavni izazov je balans izmedju funkcionalnosti i prirodnosti pokreta. Cista
nagrada za pracenje komande moze da dovede do strategija koje numericki izgledaju
dobro, ali nisu biomehanicki ubedljive. Sa druge strane, prestrogo pracenje BVH
sekvence moze da napravi politiku koja lepo imitira jedan hod, ali lose reaguje
na promenu komande. Zato je centralna ideja ovog rada da se joystick tracking
posmatra kao task objective, dok se motion podaci koriste kao pomocni signal za
stil i stabilnost, a ne kao kruta putanja koju robot mora frame-by-frame da prati.

U tom smislu, ovaj rad istrazuje kako se pomocu simulacije, PPO treninga,
referentnih podataka o hodu i pazljivo definisanog reward-a moze dobiti politika
koja je dovoljno stabilna za dvonozno kretanje i dovoljno fleksibilna za komande
korisnika. Fokus nije na tome da se odmah resi ceo problem humanoidne lokomocije
na svim mogucim terenima, vec na tome da se napravi razumljiv i prosiriv osnovni
sistem. Takav sistem kasnije moze da se nadogradi bogatijim motion datasetom,
AMP-style motion prior-om, hijerarhijskom politikom ili perceptivnim ulazima za
neravan teren.

## Ciljevi rada

Osnovni ciljevi rada su:

- Formulisati problem joystick upravljanja dvonoznim hodom kao reinforcement
  learning zadatak u simulaciji.
- Definisati observacije, akcije i reward tako da politika moze da prati komandu,
  ali i da odrzava stabilan hod.
- Ispitati korist referentnih BVH/mocap podataka za ucenje prirodnijeg pokreta.
- Uporediti ideje iz relevantnih radova: hijerarhijsko upravljanje, curriculum,
  motion tracking, AMP/ASE pristupe i masovno paralelni trening.
- Napraviti osnovu koja moze kasnije da se prosiri ka motion prior-u, vecem skupu
  pokreta i zahtevnijim terenima.

## Ocekivani doprinos

Ocekivani doprinos rada nije u uvodjenju potpuno nove RL metode, vec u prakticnoj
integraciji poznatih ideja za konkretan problem joystick-upravljane dvonozne
lokomocije. Doprinos je u tome sto se problem posmatra sistemski: od izbora
akcijskog prostora i PD kontrole, preko konstrukcije reward-a, do pitanja koliko
referentni motion pomaze ili ogranicava politiku. Takav pristup daje jasnu bazu
za eksperimentalno poredjenje i za dalje prosirenje prema savremenijim metodama
kao sto su AMP, ASE i perceptivna lokomocija na neravnom terenu.

