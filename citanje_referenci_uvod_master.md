# Citanje referenci za uvod master rada

## 1. 2017 - DeepLoco: Dynamic Locomotion Skills Using Hierarchical Deep Reinforcement Learning

- Kod: https://github.com/xbpeng/DeepLoco
- Koristi hijerarhijsko ucenje potkrepljivanjem: odvojili su hodanje od odlucivanja o tome gde treba ici.
- LLC (low-level controller) odrzava balans, pomera zglobove i pokusava da pogodi zadate pozicije sledecih koraka.
- HLC (high-level controller) posmatra teren/zadatak i LLC-u zadaje gde da postavi naredna dva koraka i u kom smeru da okrene telo.
- HLC radi na 2 Hz, tj. jednom po koraku; LLC radi na 30 Hz; fizika radi na 3000 Hz.
- Ovo je mnogo bolja ideja nego da jedna ogromna politika direktno iz heightmap-a upravlja svakim zglobom.
- Probali su i bez hijerarhije, ali takve politike nisu uspele da nauce soccer dribbling ni path following.
- LLC akcija predstavlja ciljane uglove zglobova, a zatim stabilni PD kontroler proizvodi momente.
- To je position control preko PD kontrolera, a ne direktna torque politika.
- Akcioni prostor ima 22 dimenzije.
- Koristi reference motion, dakle nije potpuno ucenje hoda od nule.
- Referentni pokret moze biti mocap ili rucno napravljen gait cycle.
- Koriste samo oko 7 sekundi mocap podataka za hodanje i okretanje.
- Iseku motion na pojedinacne korake i biraju clip koji najbolje odgovara zeljenom sledecem koraku.
- Reference motion se ne prati potpuno precizno; vise sluzi da nametne stil i pomogne ucenju.
- Phase variable eksplicitno postoji i drzi politiku sinhronizovanu sa gait ciklusom.
- Gait cycle je fiksno 1 s, odnosno 0.5 s po koraku.
- LLC observacija je 110D: relativne pozicije i rotacije delova tela, linearne i ugaone brzine, foot contacts i gait phase.
- HLC moze direktno da dobije 32 x 32 terrain heightmap oko robota, oko 11 x 11 m.
- HLC taskovi su pracenje uske staze, izbegavanje statickih i pokretnih prepreka i driblanje lopte ka cilju.
- Moze da nauci razlicite stilove: high knees, straight legs, leaning forward/sideways.
- Mogu da interpoliraju izlaze dva LLC-a i dobiju mesavinu stilova.
- Koriste actor-critic, ali nije PPO.
- Koriste CACLA-style update, gde se actor update radi samo kada je TD error pozitivan.
- Koriste experience replay, sto znaci da to nije klasicni on-policy PPO pristup.
- Simulator je Bullet, ne MuJoCo.
- Humanoid je dosta pojednostavljen: 8 rigid body linkova, 1.6 m, 42 kg.
- Zanimljivo za moj projekat: hijerarhija bi mogla da odvoji joystick/navigation politiku od same gait politike.
- Problem: LLC zna samo hodanje i skretanje, ali nema stopping behaviour.
- Zbog toga je HLC ogranicen kada treba naglo da izbegne prepreku.
- Ovo nije pravi hard-terrain walking kao danasnji radovi.
- Uglavnom bira korake i navigira po relativno ravnim povrsinama/preprekama.
- Autori navode direktno hodanje preko 3D terena kao future work.

## 2. 2017 - Emergence of Locomotion Behaviours in Rich Environments

- Originalni kod/env nije javno objavljen.
- Najblize tome iz istog DeepMind/MuJoCo ekosistema je: https://github.com/google-deepmind/dm_control
- `dm_control` nije reprodukcija ovog rada.
- Glavna ideja: ne treba rucno praviti reward za jump, crouch, turn itd.
- Treba napraviti dovoljno raznovrstan environment, pa ce takva ponasanja sama postati korisna.
- Reward je namerno veoma prost: uglavnom forward velocity + mali torque penalty.
- Humanoid dodatno dobija reward zato sto nije pao i penalty ako odluta od centra staze.
- Nema reference motion-a, mocap-a, gait phase-a ni posebno definisanog jump reward-a.
- Agent ipak sam nauci da trci, skace preko rupa, penje se, cucne ispod platforme i zaobilazi zidove.
- Environment oblikuje ponasanje umesto detaljnog reward engineering-a.
- Koriste procedurally generated course: nova verzija terena u svakoj epizodi.
- Teren ukljucuje hurdles, gaps, ramps, hills, rubble/variable terrain, slalom walls i platforme.
- Platforme se preskacu ili se agent provlaci ispod njih.
- Imaju single-terrain trening.
- Imaju mixture, gde se po epizodi bira terrain type.
- Imaju mixed terrain, gde se prepreke kombinuju u istom course-u.
- Implicit curriculum: lakse i teze prepreke postoje zajedno.
- Agent prvo slucajno resava lake prepreke i postepeno dolazi do komplikovanijih ponasanja.
- Rade i eksplicitni curriculum, gde prepreke postaju teze kako agent napreduje kroz stazu.
- Curriculum brze nauci visoke prepreke nego kada su lake i teske prepreke nasumicno izmesane.
- Kompleksniji environment nekad olaksava ucenje jer smanjuje prostor za glupa, overfitovana resenja.
- Trening na preprekama dao je vecu robustnost i na promene koje nisu bile deo treninga.
- Testirali su promene friction-a, incline-a, actuator strength-a i povrsine.
- Koriste tri tela: planar walker, quadruped i humanoid.
- Sva tela su direct torque-controlled.
- Humanoid ima 28 DoF i 21 actuated dimension.
- Koriste MuJoCo.
- DPPO = Distributed PPO.
- Veliki broj workers-a paralelno skuplja iskustva i racuna gradijente.
- Pristup je on-policy.
- Nije GPU massive parallelism kao `legged_gym`.
- Vise je distributed CPU/workers pristup.
- Za humanoid su koristili batch od 128.000 timesteps po update-u u benchmark eksperimentima.
- Network za humanoid benchmark: 300 -> 200 -> 100, tanh.
- Politika outputuje mean i standard deviation Gaussian distribucije za torque actions.
- Observacije dele na proprioception i exteroception.
- Proprioception: joint angles/velocities, torso velocity, accelerometer, gyroscope i contact senzori.
- Humanoid ima i joint torque senzore za donje ekstremitete.
- Exteroception: pozicija u odnosu na centar staze + terrain height samples ispred tela.
- Poseban terrain network modulira proprioceptive locomotion network.
- To je ucilo brze od obicne fully connected mreze gde se sve samo spoji.
- Nije bas bez reward engineering-a kako naslov zvuci.
- Ipak imaju torque penalty, center-of-track penalty, alive reward i neke pose constraints.
- Najbitnije za moj projekat: mozda ne moram posebno da pravim reward za svaki korak preko prepreke.
- Dovoljno dobar procedural terrain + curriculum moze sam da izazove takva ponasanja.
- Pokreti su funkcionalni, ali izgledaju cudnije i manje prirodno nego kod DeepLoco/DeepMimic.

## 3. 2018 - DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills

- Originalni kod: https://github.com/xbpeng/DeepMimic
- Jos jedna stvar koja deluje korisno je multi-clip reward, pored RSI i ET.
- Politike su trenirane pomocu PPO algoritma (Proximal Policy Optimization), koji je pokazao state-of-the-art rezultate na vise zahtevnih control problema.
- Phase variable, odnosno `phi in [0, 1]`, takodje je ukljucen u state features.
- `phi = 0` oznacava pocetak pokreta, a `phi = 1` oznacava kraj.
- Spherical joints su predstavljeni u axis-angle formi.
- Revolute joints su predstavljeni skalarnim uglovima rotacije. Pitam se sta to tacno znaci u ovom kontekstu.
- PD kontroleri su pokazali da mogu da poboljsaju performanse i brzinu ucenja za odredjene motion control zadatke. Ovo moze da bude dobar citat.
- Zasto ReLU?
    - Heightmap `H` se obradjuje pomocu 3 konvoluciona sloja sa 16 filtera velicine 8 x 8, zatim 32 filtera velicine 4 x 4 i jos 32 filtera velicine 4 x 4.
    - Feature maps se zatim obradjuju pomocu 64 fully connected jedinice.
    - Dobijene karakteristike se spajaju sa ulaznim stanjem `s` i ciljem `g`, pa se obradjuju kroz dva fully connected sloja sa 1024 i 512 jedinica.
    - Izlaz `mu(s)` proizvodi sloj sa linearnim jedinicama.
    - ReLU aktivacije se koriste u svim skrivenim slojevima.
    - Politika se azurira pomocu gradijenata izracunatih iz surrogate objective-a, pri cemu se advantages `A_t` racunaju pomocu GAE(lambda).
- Posto vecina formulacija pretpostavlja nepoznat MDP, agent mora kroz interakciju sa okruzenjem da zakljuci strukturu MDP-a i otkrije stanja visoke vrednosti ka kojima treba da tezi.
- Predlozena su brojna algoritamska poboljsanja za exploration, npr. metrike za novelty ili information gain.
- Ipak, manje paznje je posveceno strukturi epizoda tokom treninga i njihovom potencijalu da vode exploration.
- Initial state distribution `p(s0)` odredjuje u kojim stanjima agent pocinje epizodu.
- Cest izbor za `p(s0)` jeste da se agent uvek postavi u fiksno stanje.
- Medjutim, kod imitacije zeljenog pokreta jednostavna strategija je da se karakter inicijalizuje u pocetno stanje pokreta i pusti da tokom epizode ide ka kraju pokreta.
- Epizoda se zavrsava ili posle fiksnog vremena, ili kada se aktiviraju odredjeni uslovi za prekid.
- Dodati kolonu za early termination condition.
- Za locomotion je cest uslov za early termination (ET) detekcija pada, npr. pad ispod odredjenog praga visine.
- Moguce je trenirati jednu politiku za kolekciju clipova.
- Medjutim, ucenje vise skillova zajedno moze biti tesko kako broj skillova raste, pa politika moze da ne nauci nijedan skill dovoljno dobro.
- Alternativa je divide-and-conquer strategija: odvojene politike se treniraju za razlicite skillove, a zatim se integrisu u composite policy.
- Posto value function procenjuje ocekivane performanse politike u datom stanju, value functions mogu da se koriste za odredjivanje najprikladnijeg skilla u datom stanju.
- Za skup politika i njihovih value funkcija `{V_i(s), pi_i(a|s)}^k_{i=1}`, composite policy `Pi(a|s)` moze da se konstruise pomocu Boltzmann distribucije.

## 4. 2021 - Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning

- Kod: https://github.com/leggedrobotics/legged_gym
- Masivni paralelizam na jednom GPU-u: prakticno treniraju sve za nekoliko minuta. To je kao speedrun pristup.
- Trening traje manje od 4 minuta za flat terrain i manje od 20 minuta za hard/uneven terrain.
- Ovde uneven terrain uglavnom znaci stepenice i razliciti pravougaoni objekti, bez nagiba, bez slobodnog neravnog reljefa i bez drugih vrsta prepreka.
- Pise da je rad sim2real.
- OpenAI block reorientation task se trenirao do 14 dana, a Rubik's cube politika nekoliko meseci. To je zanimljivo poredjenje.
- Smanjenje vremena treninga pomocu masovno paralelnih pristupa, kao u ovom radu, moze da poboljsa kvalitet i skrati time-to-deployment DRL politika, jer se training setup moze cesce iterirati u istom vremenu.
- Hardverski sklop:
    - GPU: NVIDIA RTX A6000, 48 GB GDDR6
    - CPU: Intel Core i9-11900K
    - Paralelne simulacije: obicno 4096 robota
    - Trening: oko 4 minuta na ravnom terenu i manje od 20 minuta na neravnom terenu za 1500 PPO update-a
- Pristup je on-policy.
- MuJoCo je napravljen za CPU, zato koristimo MJX koji implementira MuJoCo preko GPU-a.
- Lose je kada je ovako podeljeno:
    - CPU: simulacija, reward, observacije
    - GPU: neuronska mreza i update politike
- Bolje je kada je sve na GPU-u.
- Koriste PPO.
- Epizoda traje 20 s.
- Reset mora pazljivo da se obradi: kada robot padne, reset je pravi kraj i ne racuna se buduca vrednost; kada istekne vreme, resetuje se fizicki, ali critic nastavlja target pomocu svoje procene.
- Tereni koji se koriste za trening i testiranje u simulaciji:
    - Randomly rough terrain sa varijacijama od 0.1 m.
    - Sloped terrain sa nagibom od 25 stepeni.
    - Stairs.
- Pitanje: da li je ovo hiljadu robota u jednom environment-u?
- Prethodni radovi su pokazali koristi od automatskog curriculum-a tezine zadatka za ucenje kompleksnih locomotion politika.
- I oni nalaze da je kljucno prvo trenirati politiku na laksim terenima, pa zatim progresivno povecavati kompleksnost.
- Predlozena curriculum struktura je dobro prilagodjena masovno paralelnom rezimu.
- Sa hiljadama robota mogu direktno da koriste trenutni napredak robota kroz curriculum kao distribuciju performansi politike.
- Ne moraju da uce tu distribuciju pomocu generator network-a.
- Metoda ne zahteva mnogo tuning-a i jednostavna je za paralelnu implementaciju uz skoro nulti processing cost.
- Uklanjaju racunski trosak ponovnog uzorkovanja i regenerisanja novih terena koji je potreban kod particle filter pristupa.
- Koriste 147 miliona environment timesteps.

### Observacije

Politika prima:

- Linearnu i ugaonu brzinu baze.
- Projektovanu gravitaciju.
- Pozicije i brzine zglobova.
- Prethodne akcije.
- Zadatu linearnu i ugaonu brzinu.
- 108 merenja visine terena oko baze.

### Akcije i kontrola

Politika outputuje zeljene pozicije zglobova.

PD kontroler ih pretvara u motor torques:

\[
\tau = K_p(q^* - q) - K_d\dot q
\]

Zato je ovo position control through PD, a ne direct torque control.

### Reward

\[
\phi(x)=\exp\left(-\frac{\|x\|^2}{0.25}\right)
\]

| Clan reward-a | Definicija | Tezina |
|---|---|---:|
| Pracenje linearne brzine | \(\phi(v^*_{b,xy}-v_{b,xy})\) | \(1dt\) |
| Pracenje ugaone brzine | \(\phi(\omega^*_{b,z}-\omega_{b,z})\) | \(0.5dt\) |
| Vertikalna linearna brzina | \(-v_{b,z}^2\) | \(4dt\) |
| Roll/pitch ugaona brzina | \(-\|\omega_{b,xy}\|^2\) | \(0.05dt\) |
| Kretanje zglobova | \(-\|\ddot q_j\|^2-\|\dot q_j\|^2\) | \(0.001dt\) |
| Momenti u zglobovima | \(-\|\tau_j\|^2\) | \(0.00002dt\) |
| Brzina promene akcije | \(-\|\dot q_j^*\|^2\) | \(0.25dt\) |
| Sudari | \(-n_{\text{collision}}\) | \(0.001dt\) |
| Vreme stopala u vazduhu | \(\sum_f(t_{\text{air},f}-0.5)\) | \(2dt\) |

Base contact izaziva reset. Knee, shank i invalid foot contacts racunaju se kao collisions. Nema gait phase-a, reference motion-a niti gait-dependent reward-a.

### Actor i critic

Rad opisuje samo observation vector politike i ne navodi da critic dobija dodatne privileged observations. Zato se, strogo po radu, ne navodi poseban privileged critic input.

![alt text](image.png)

## 5. 2021 - AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control

- Kod: https://github.com/xbpeng/MimicKit
- Za razliku od standardnih tracking objective-a, koji mere slicnost poze u odnosu na konkretan referentni pokret, motion prior vraca opstu ocenu slicnosti pokreta karaktera sa pokretima iz dataseta.
- Ne poredi se eksplicitno sa jednim konkretnim motion clipom.
- Za dati motion dataset, motion prior se trenira pomocu GAIL framework-a da predvidi da li je state transition `(s_t, s_{t+1})` pravi uzorak iz dataseta ili fake uzorak koji je proizveo karakter.
- Adversarial RL tehnike su poznate kao veoma nestabilne.
- Zato autori opisuju vise design odluka koje stabilizuju trening i daju kvalitetnije rezultate.
- AMP kombinuje adversarial imitation learning i reinforcement learning.
- Glavna ideja: odvojiti sta agent treba da uradi od toga kako pokret treba da izgleda.
- Task reward govori sta treba da uradi, npr. idi napred, dodji do mete, udari metu.
- Motion dataset definise stil, tj. kako ti pokreti treba da izgledaju.
- Ukupni reward je kombinacija:

\[
r_t = w_G r_t^G + w_S r_t^S
\]

- \(r_t^G\) = task reward.
- \(r_t^S\) = style reward koji dolazi od discriminator-a.
- Za razliku od standardnog motion tracking-a, ne poredi se sa jednim tacno odredjenim reference frame-om ili clipom.
- Nema unapred izabranog motion clipa koji agent mora trenutno da prati.
- Nema potrebe da se rucno pravi motion selector ili planner koji bira walk, jump, roll itd.
- Dataset moze da bude neuredjen skup motion clipova bez labela i bez rucno definisanih prelaza.
- Discriminator dobija tranziciju:

\[
(s_t,s_{t+1})
\]

- Zatim pokusava da odredi da li je tranzicija:
    - pravi uzorak iz motion dataseta
    - fake pokret koji je proizvela politika
- Agent dobija veci style reward sto discriminator vise veruje da pokret dolazi iz dataseta.
- Nije dovoljno da jedna poza izgleda dobro.
- Promena izmedju dve poze mora da izgleda kao pravi pokret.
- Zato discriminator posmatra state transitions, a ne samo pojedinacna stanja.
- Prakticno je GAIL/GAN princip primenjen na fizicki simulirane pokrete.
- Politika pokusava da zavara discriminator.
- Discriminator pokusava da razlikuje mocap od pokreta politike.
- Kada trening uspe, raspodela pokreta agenta postaje slicna raspodeli pokreta iz motion dataseta.
- Motion prior nije klasicni probabilisticki model koji direktno generise pokret.
- Ovde motion prior zapravo daje reward koji ocenjuje koliko pokret pripada stilu dataseta.
- Veoma bitna stvar: task reward i style reward treniraju politiku zajedno.
- Nije prvo cista imitacija, pa posle potpuno odvojeni fine-tuning.
- Politika tokom treninga istovremeno uci da zavrsi task i da se krece prirodno.
- Primer: obstacle course task reward moze samo da nagradjuje napredovanje.
- Dataset moze da sadrzi running, jumping i rolling.
- AMP sam bira kada je koji pokret koristan.
- Moze automatski da kombinuje vise skillova iz dataseta u jednom tasku.
- Primer: trcanje -> skok preko prepreke -> kolut -> ponovno trcanje.
- Ti prelazi ne moraju eksplicitno da postoje kao jedan motion clip.
- Politika moze da interpolira i generalizuje izmedju motion clipova.
- Zato nije samo playback ili motion matching.
- Nema eksplicitnog phase variable-a kao DeepMimic.
- Nema frame-by-frame pracenja reference motion-a.
- Nema rucno napravljenih pose, velocity, end-effector i COM imitation reward-a.
- DeepMimic reward mora rucno da kombinuje slicnost poza, brzina zglobova, end-effector-a i centra mase.
- AMP discriminator sam uci koje karakteristike razlikuju dobre pokrete od losih.
- Ovo dosta smanjuje rucni reward engineering.
- Ipak, task reward i dalje mora da se napravi za konkretan zadatak.
- Znaci, AMP ne uklanja reward engineering potpuno.
- Uklanja najveci deo rucnog style/imitation reward-a.
- Adversarial RL je nestabilan.
- Discriminator moze da postane previse dobar i onda politika dobija skoro beskoristan reward.
- Moze i da nauci pogresne, trivijalne karakteristike po kojima razlikuje mocap od pokreta politike.
- Zato su morali da uvedu vise stabilizacionih tehnika.
- Koriste least-squares discriminator objective umesto standardnog binary cross-entropy GAN objective-a.
- Real transitions treba da imaju output \(+1\).
- Policy/fake transitions treba da imaju output \(-1\).
- Discriminator loss je otprilike:

\[
\mathcal{L}_D =
\mathbb{E}_{d^{\mathcal{M}}}
\left[(D(s_t,s_{t+1})-1)^2\right]
+
\mathbb{E}_{d^\pi}
\left[(D(s_t,s_{t+1})+1)^2\right]
\]

- Least-squares objective daje stabilnije i korisnije gradijente od klasicnog GAN loss-a.
- Style reward se racuna iz discriminator output-a:

\[
r_t^S =
\max\left[
0,\,
1-\frac{1}{4}(D(s_t,s_{t+1})-1)^2
\right]
\]

- Reward je ogranicen izmedju 0 i 1.
- Najbolji reward je kada discriminator outputuje vrednost blizu \(1\), tj. kada smatra da je pokret realan.
- Koriste gradient penalty.
- Gradient penalty tera discriminator da bude gladak oko motion-data uzoraka.
- Bez toga discriminator moze da napravi veoma ostru granicu i destabilizuje policy learning.
- Gradient penalty se primenjuje na gradijent discriminator-a u odnosu na real motion samples.
- Koriste replay buffer za policy transitions pri treniranju discriminator-a.
- Discriminator zato ne vidi samo najnovije pokrete politike.
- Replay buffer smanjuje nagle promene distribucije fake podataka.
- Ovo je zanimljivo jer je PPO on-policy, ali discriminator ipak koristi replay buffer.
- Policy update je i dalje PPO/on-policy.
- Discriminator training nije ogranicen samo na trenutni PPO rollout.
- Koriste normalization ulaza discriminator-a.
- Motion features sa potpuno razlicitim skalama bi inace pravile nestabilan trening.
- Koriste weight decay za discriminator.
- Cilj je da se discriminator ne overfituje na trenutni motion dataset i trenutnu politiku.
- Ogranicavaju discriminator logits/reward kako reward ne bi eksplodirao.
- Bitno je pravilno balansirati task i style reward.
- Ako je style reward previse jak, agent izgleda prirodno, ali moze da ignorise task.
- Ako je task reward previse jak, agent zavrsi task koristeci cudne i neprirodne pokrete.
- Politika moze da nauci pokrete koji nisu identicni mocap clipovima, ali i dalje pripadaju istom stilu.
- Ovo je velika razlika u odnosu na striktno tracking-based imitation.
- Agent ima slobodu da prilagodi pokret fizici, preprekama i tasku.
- Style dataset moze da sadrzi samo relevantne demonstracije, bez task-specific anotacija.
- Testirali su humanoid, dog, dragon i druge character modele.
- Taskovi ukljucuju:
    - target heading
    - target location
    - strike
    - throwing
    - obstacle course
    - locomotion po razlicitim terenima
- Isti framework radi sa veoma razlicitim anatomijama i stilovima.
- Koriste PPO.
- Pristup je on-policy.
- Actor i critic su MLP mreze.
- Simulator u originalnom radu je Isaac Gym.
- Koriste GPU-accelerated massively parallel simulation.
- Koriste veliki broj paralelnih environment-a.
- Politika outputuje target joint positions.
- PD kontroler zatim racuna torques.
- Znaci, to je position control kroz PD, a ne direct torque control.
- Humanoid politika radi na 30 Hz.
- Fizika se simulira na visoj frekvenciji, sa vise simulation substeps po policy action-u.
- Observacija uglavnom sadrzi:
    - relativne pozicije delova tela
    - relativne rotacije delova tela
    - linearne brzine
    - ugaone brzine
    - task-specific informacije
- Globalna horizontalna pozicija nije potrebna za style discriminator.
- Globalni heading se uklanja kada nije bitan za stil.
- Tako discriminator ocenjuje oblik pokreta, a ne gde se karakter nalazi u svetu.
- Discriminator features ne moraju biti iste kao policy observation.
- Mogu da mu daju samo informacije relevantne za prepoznavanje stila.
- Pocetna stanja se uzorkuju iz motion dataseta.
- Agent zato pocinje iz razlicitih poza i delova pokreta.
- To olaksava ucenje i povecava pokrivenost motion distribucije.
- Koriste i random state initialization, slicno DeepMimic-u.
- Politika mora da nastavi pokret iz razlicitih stanja, a ne samo iz jedne pocetne stojece poze.
- AMP moze da pravi prirodne tranzicije izmedju razlicitih pokreta bez eksplicitnog transition dataseta.
- Autori porede AMP sa hand-designed imitation objective-om.
- Kvalitet pokreta je slican tracking-based metodama, ali AMP zahteva mnogo manje specificnog reward design-a.
- AMP je fleksibilniji kada dataset ima veliki broj razlicitih clipova.
- Standardni tracking pristup tada mora nekako da odredi koji clip i koji frame treba pratiti.
- AMP samo proverava da li trenutna tranzicija izgleda kao deo ukupnog motion dataseta.
- Ogranicenje: discriminator ne garantuje da ce sva ponasanja iz dataseta biti naucena.
- Politika koristi ona ponasanja koja su korisna za task.
- Retki ili nepotrebni motion clipovi mogu biti ignorisani.
- Nema eksplicitni latent \(z\) za izbor skilla kao ASE.
- AMP nema direktan mehanizam da zahtevamo odredjeni skill iz velikog dataseta.
- Skill selection je implicitno odredjen task reward-om i trenutnim stanjem.
- ASE je kasnije dodat upravo da bi napravio eksplicitan latentni skill space.
- AMP: jedna politika uci task i koristi motion prior da zadrzi stil.
- ASE: prvo uci veliki latentni repertoar reusable skillova, pa HLC bira skill \(z\).
- AMP je jednostavniji od ASE jer nema encoder, mutual-information objective ni poseban high-level controller.
- Ali je manje reusable ako se promeni task.
- Za novi task se uglavnom trenira nova AMP politika sa novim task reward-om.
- Veoma zavisi od kvaliteta motion dataseta.
- Los retargeting, neizvodljive poze ili veliki mismatch anatomije mogu da pokvare discriminator i politiku.
- Discriminator moze da nagradi vizuelno slican pokret koji ipak ne predstavlja tacno zeljenu semantiku.
- On uci statistiku motion podataka; ne razume da li agent zaista hoda, trci ili udara.
- Bitno za moj projekat: umesto rucnog reference tracking reward-a mogao bih da imam:
    - joystick velocity tracking kao task reward
    - AMP discriminator reward kao style reward
- Tako politika ne bi morala da prati jednu tacnu BVH sekvencu i phase.
- Mogla bi slobodnije da prilagodi korake promeni joystick komande i perturbacijama.
- Ovo bi verovatno bilo bolje za menjanje pravca i brzine nego strogo pracenje jednog gait cycle-a.
- Ali zahteva vise motion podataka koji pokrivaju hodanje, skretanje, ubrzavanje, usporavanje i recovery.
- Moj trenutni jedan BVH hod verovatno nije dovoljno raznovrstan da iskoristi glavnu prednost AMP-a.
- Ako dataset sadrzi samo jednu vrstu hoda, AMP bi uglavnom postao komplikovaniji nacin da se nametne isti stil.
- Potencijalno dobar kompromis: task reward za joystick komandu + AMP samo kao soft motion prior.

## 6. 2022 - ASE: Large-Scale Reusable Adversarial Skill Embeddings for Physically Simulated Characters

- Kod: https://github.com/nv-tlabs/ASE/
- Koristi imitation framework + unsupervised reinforcement learning.
- Koristi veliki dataset motion clipova bez biranja jednog konkretnog referentnog pokreta.
- Dataset ne mora da bude oznacen ni podeljen po skillovima.
- Znaci, ne kazes: ovo je trcanje, ovo je udarac, ovo je ustajanje.
- Model sam treba da organizuje razlicita ponasanja unutar latentnog prostora.
- Uce jedan veliki reusable low-level controller, umesto nove politike od nule za svaki task.
- Prvo nauci veliki repertoar skillova, a posle se ti skillovi koriste za konkretne taskove.
- Latentni vektor \(z\) predstavlja skill/stil ponasanja.
- Politika prima trenutno stanje karaktera i latentni skill:

\[
\pi(a_t \mid s_t,z)
\]

- Promenom \(z\) dobijaju se razlicita ponasanja iz iste politike.
- Skill nije eksplicitna labela poput `walk`, `run` ili `kick`.
- Latent space je continuous, tako da moze da interpolira i pravi prelaze izmedju skillova.
- Moguce je dobiti ponasanja koja nisu identicna nijednom pojedinacnom motion clipu.
- Agent dobija nagradu ako zavara discriminator \(D\), tj. ako pokreti izgledaju kao da dolaze iz motion dataseta.
- Discriminator poredi tranzicije agenta sa tranzicijama iz motion dataseta:

\[
(s_t,s_{t+1})
\]

- Ne poredi samo jednu pozu, nego kako se stanje menja iz jednog trenutka u sledeci.
- Tako se uci dinamika i stil pokreta, a ne samo da karakter izgleda dobro u pojedinacnom frame-u.
- Cilj je da raspodela tranzicija agenta bude slicna raspodeli tranzicija iz dataseta.
- Adversarial objective je povezan sa minimizovanjem Jensen-Shannon divergencije izmedju te dve raspodele.
- Prakticno: sto discriminator teze razlikuje agenta od mocap-a, pokreti su slicniji motion podacima.
- Discriminator reward:

\[
r_t^{D}=-\log\left(1-D(s_t,s_{t+1})\right)
\]

- Problem: samo adversarial imitation nije dovoljan.
- Bez dodatnog cilja politika moze da ignorise \(z\) i stalno koristi nekoliko najlaksih pokreta.
- To bi bio mode collapse: dataset ima mnogo skillova, ali agent nauci samo mali broj.
- Zato maksimalizuju mutual information izmedju tranzicije i latentnog skilla:

\[
I((s_t,s_{t+1});z)
\]

- Encoder \(q(z\mid s_t,s_{t+1})\) pokusava da iz izvedenog pokreta pogodi koji je latentni vektor koriscen.
- Politika zato dobija dodatnu nagradu:

\[
\beta\log q(z\mid s_t,s_{t+1})
\]

- Ako razliciti latentni vektori proizvode isto ponasanje, encoder ne moze da ih razlikuje.
- Zato politika mora da napravi razlicite i prepoznatljive skillove za razlicite vrednosti \(z\).
- Znaci, imaju dva cilja:
    - pokret mora da izgleda kao da dolazi iz motion dataseta
    - razliciti latentni vektori moraju da proizvode razlicita ponasanja
- Ovo je glavna razlika u odnosu na AMP.
- AMP uglavnom uci jednu politiku za odredjeni motion ili manju distribuciju slicnih motion-a.
- ASE pokusava da smesti veliki i raznovrstan skup ponasanja u jedan latentni skill space.
- Koristi hierarchical RL.
- ASE politika je low-level controller.
- High-level politika ne bira direktno joint actions, nego bira latentni skill \(z\).
- Low-level controller onda pretvara \(z\) u fizicki pokret.
- High-level controller moze da kombinuje skillove kako bi resio novi task.
- Primeri downstream taskova:
    - heading: kretanje u zadatom smeru
    - location: dolazak do zadate lokacije
    - reach: dodirivanje zadate mete
    - strike: udaranje mete
    - dribbling i drugi taskovi prikazani u radu
- Task reward moze da bude veoma jednostavan.
- Ne mora rucno da se definise kako tacno treba trcati, okrenuti se ili udariti.
- High-level politika dobija task reward, a ASE latent space joj daje vec naucena prirodna ponasanja.
- Dobra ideja: complex behaviour iz jednostavnog task reward-a, jer low-level vec poseduje motor skills.
- Koriste PPO.
- Pristup je on-policy.
- Simulator je NVIDIA Isaac Gym.
- Simulation i neural network training su na GPU-u.
- Koriste massively parallel GPU simulation.
- Koriste hiljade paralelnih karaktera.
- Navode vise od 10 godina simuliranog iskustva prikupljenog tokom treninga.
- To je simulated experience, naravno ne 10 godina stvarnog wall-clock vremena.
- Action je target rotation za zglobove.
- PD kontroler pretvara target joint rotations u torques.
- Znaci, to je position control through PD, a ne direktan torque output politike.
- Observacija ukljucuje stanje tela: pozicije/rotacije delova tela i njihove brzine.
- Discriminator ne koristi apsolutnu globalnu poziciju i heading kada nisu bitni.
- Time pokret moze da se primeni na razlicitim mestima i u razlicitim smerovima.
- Nema eksplicitni gait phase kao DeepLoco/DeepMimic.
- Nema pracenje jednog tacnog frame-a iz reference motion-a.
- Ne mora da zna kom motion clipu trenutno pripada uzorak.
- Motion dataset u eksperimentima sadrzi veliki broj razlicitih svakodnevnih i atletskih pokreta.
- Koristi AMASS dataset za veliki deo eksperimenata.
- AMASS pokreti se retarget-uju na njihov simulated humanoid.
- Trenirali su i character sa sword-and-shield datasetom.
- Repo daje sword-and-shield motion podatke i pretrained modele.
- Recovery states: deo epizoda pocinje iz fallen state-a.
- U implementaciji postoji 10% verovatnoce inicijalizacije u fallen state-u.
- Agent zato eksplicitno nauci da ustane umesto da odmah bude resetovan.
- Ovo je jako bitno jer se ustajanje posle pada pretvara u deo skill repertoara.
- Task u repou se zove `HumanoidAMPGetup`.
- Trained model moze da se testira sa `HumanoidPerturb`.
- Tada se na karakter bacaju projektili kako bi se proverila robustnost.
- Consistent recovery from perturbations: agent ne samo da imitira lepe pokrete nego moze da povrati balans i nastavi.
- Dobijaju prirodne tranzicije izmedju skillova bez rucnog spajanja motion clipova.
- Latent interpolation daje postepene promene, a ne naglo prebacivanje animacija.
- Rade latent space visualization i vidi se da se slicna ponasanja grupisu.
- Npr. razlicite vrste locomotion-a mogu biti blizu jedna drugoj, a potpuno drugaciji skillovi dalje.
- Ipak, latent nema garantovano ljudski razumljivo znacenje.
- Ne mozes unapred da znas koji \(z\) znaci trcanje ili udarac.
- High-level politika mora sama da nauci koji delovi latentnog prostora su korisni.
- Razlikovanje skilla iz dataseta i necega sto je agent sam napravio nije strogo binarno.
- Agent ne bira samo gotov clip.
- On generise novo fizicki validno ponasanje koje kombinuje karakteristike naucene iz dataseta.
- Zato moze da sintetise strategiju koja nije direktno snimljena, ali i dalje izgleda kao motion data.
- Veliki benefit u odnosu na obicnu imitation policy: isti pretrained model se reuse-uje za mnogo taskova.
- Task-specific learning je laksi jer se ne uci osnovna motorika ponovo.
- Ogranicenje: kvalitet skillova potpuno zavisi od motion dataseta.
- Ako dataset nema neku vrstu ponasanja, latent space verovatno nece imati dobar prior za nju.
- Ne garantuje da ce pokriti svaki motion clip jednako dobro.
- Jednostavniji i cesci pokreti mogu dominirati nad retkim i komplikovanim pokretima.
- Mutual information smanjuje mode collapse, ali ga ne resava savrseno.
- Task-specific high-level controller i dalje zahteva dodatni RL trening.
- Nije zero-shot resavanje novih taskova.
- Pretrained ASE controller je reusable, ali novi HLC mora da nauci kako da koristi latent space.
- Bitno za moj projekat: mogao bih prvo da naucim reusable locomotion latent space iz vise hodova.
- Onda joystick politika ne bi direktno upravljala sa 18 zglobova.
- Joystick/high-level politika bi birala latentni skill, a ASE low-level politika bi pravila pokret.
- Ovo bi moglo da omoguci razlicite vrste hoda, okretanje, ubrzavanje i recovery u istoj politici.
- Ali ASE je mnogo komplikovaniji od obicnog PPO walker-a: discriminator + encoder + politika + kasnije HLC.
- Zahteva veliki i kvalitetno retargetovan motion dataset.
- Repo je sada oznacen kao deprecated.
- Autori preporucuju noviji MimicKit za savremeniju implementaciju.

## 7. 2026 - Hiking in the Wild: A Scalable Perceptive Parkour Framework for Humanoids

- Kod: https://github.com/project-instinct/InstinctLab
- Projekat: https://project-instinct.github.io/hiking-in-the-wild/
- End-to-end perceptive locomotion: raw depth image + proprioception direktno u joint actions.
- Nema elevation map, external localization ni poseban planner.
- Koristi single-stage RL i PPO.
- Ima zero-shot sim2real na full-size humanoidu.
- Dostize do 2.5 m/s u realnom svetu.
- Depth camera radi do 60 Hz.
- Koristi MoE arhitekturu jer jedna politika mora da pokrije mnogo razlicitih terena i skillova.
- Observacija: angular velocity, projected gravity, commands, joint positions/velocities, previous action i depth history.
- Akcija: 29 target joint positions, a zatim PD kontroler proizvodi torques.
- To je position control preko PD kontrolera, a ne direct torque politika.
- Koristi AMP motion prior da pokreti ostanu prirodniji.
- Tereni: stepenice, slope, neravna trava, kamenje i discrete gaps.
- Automatski detektuje ivice na proizvoljnim terrain mesh-evima.
- Foot Volume Points: virtuelne tacke unutar stopala.
- Kaznjavaju kontakt/penetraciju tih tacaka sa ivicama.
- Tako agent nauci da celo stopalo postavi na ravnu povrsinu, a ne pola stopala na ivicu.
- Ovo smanjuje slippage i padove u realnom svetu.
- Flat Patch Sampling automatski nalazi ravne i fizicki dostupne target pozicije.
- Velocity commands se generisu prema relativnoj poziciji targeta.
- Resava reward hacking gde agent vrti telo u mestu umesto da prelazi prepreke.
- Depth simulacija koristi GPU ray-casting preko NVIDIA Warp-a.
- Dodaju realne depth noise/artifact-e radi sim2real transfera.
- Temporal depth history je bitan; jedan depth frame daje losije rezultate.
- Termination:
    - time-out
    - izlazak iz granica terena
    - illegal torso contact
    - unstable orientation
    - preniska root visina
- Ogranicenje: samo jedna forward-facing kamera.
- Zbog toga prakticno nema dobro backward ni lateral kretanje.
- Navode i mode collapse kada jedna politika istovremeno uci previse terena i gait modova.
- Bitno za moj projekat: ovde perception ne rekonstruise mapu, nego direktno utice na locomotion politiku.
- Edge penalty je posebno zanimljiv za moj problem kontakta stopala, klizanja i losih footholdova.
