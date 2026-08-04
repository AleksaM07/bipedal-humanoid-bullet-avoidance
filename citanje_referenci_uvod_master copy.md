1. 2017 - DeepLoco: Dynamic Locomotion Skills Using Hierarchical Deep Reinforcement Learning
    - kod: https://github.com/xbpeng/DeepLoco
    - hierarchical RL: odvojili su hodanje od razmisljanja gde treba ici
    - LLC (low-level controller) odrzava balans, pomera zglobove i pokusava da pogodi zadate pozicije sledecih koraka
    - HLC (high-level controller) gleda teren/zadatak i LLC-u zadaje gde da postavi naredna dva koraka i u kom smeru da okrene telo
    - HLC radi na 2 Hz, tj. jednom po koraku; LLC na 30 Hz; fizika na 3000 Hz
    - mnogo bolja ideja nego da jedna ogromna policy direktno iz heightmapa upravlja svakim zglobom
    - probali su i bez hijerarhije i takve policy nisu uspele da nauce soccer dribbling ni path following
    - LLC action = target joint angles, posle stable PD controller pravi torques
    - position control preko PD, nije direct torque policy
    - 22D action space
    - koristi reference motion, nije potpuno ucenje hoda od nule
    - reference moze biti mocap ili rucno napravljen gait cycle
    - koriste samo oko 7 sekundi mocap walking + turning podataka
    - iseku motion na pojedinacne korake i biraju clip koji najbolje odgovara zeljenom sledecem koraku
    - reference motion ne prati potpuno precizno, vise sluzi da nametne stil i pomogne learningu
    - phase variable eksplicitno postoji i drzi policy sinhronizovanu sa gait ciklusom
    - gait cycle je fiksno 1 s, odnosno 0.5 s po koraku
    - LLC observation je 110D: relativne pozicije i rotacije delova tela, linearne/angularne brzine, foot contacts i gait phase
    - HLC moze direktno da dobije 32×32 terrain heightmap oko robota, oko 11×11 m
    - HLC taskovi: pracenje uske staze, izbegavanje statickih i pokretnih prepreka i driblanje lopte ka cilju
    - moze da nauci razlicite stilove: high knees, straight legs, leaning forward/sideways
    - mogu da interpoliraju izlaze dva LLC-a i dobiju mesavinu stilova
    - actor-critic, ali nije PPO
    - koriste CACLA-style update gde se actor update radi samo kada je TD error pozitivan
    - koriste experience replay, znaci nije klasicni on-policy PPO pristup
    - simulator je Bullet, ne MuJoCo
    - humanoid je dosta pojednostavljen: 8 rigid body linkova, 1.6 m, 42 kg
    - zanimljivo za moj projekat: hijerarhija bi mogla da odvoji joystick/navigation policy od same gait policy
    - problem: LLC zna samo hodanje i skretanje, nema stopping behaviour
    - zbog toga je HLC ogranicen kad treba naglo da izbegne prepreku
    - nije pravi hard-terrain walking kao danasnji radovi
    - uglavnom bira korake i navigira po relativno ravnim povrsinama/preprekama
    - autori navode direktno hodanje preko 3D terena kao future work


2. 2017 - Emergence of Locomotion Behaviours in Rich Environments
    - originalni kod/env nije javno objavljen
    - najblize tome iz istog DeepMind/MuJoCo ekosistema: https://github.com/google-deepmind/dm_control
    - dm_control nije reprodukcija ovog rada
    - glavna fora: nemoj rucno praviti reward za jump, crouch, turn itd.
    - napravi dovoljno raznovrstan environment pa ce ta ponasanja sama postati korisna
    - reward je namerno veoma prost: uglavnom forward velocity + mali torque penalty
    - humanoid dodatno dobija reward sto nije pao i penalty ako odluta od centra staze
    - nema reference motiona, mocapa, gait phase-a ni posebno definisanog jump rewarda
    - agent ipak sam nauci da trci, skace preko rupa, penje se, cucne ispod platforme i zaobilazi zidove
    - environment shapes behaviour umesto detaljnog reward engineeringa
    - procedurally generated course: nova verzija terena u svakoj epizodi
    - terrain: hurdles, gaps, ramps, hills, rubble/variable terrain, slalom walls i platforme
    - platforme se preskacu ili se agent provlaci ispod njih
    - imaju single-terrain trening
    - imaju mixture gde se po epizodi bira terrain type
    - imaju mixed terrain gde se prepreke kombinuju u istom course-u
    - implicit curriculum: lakse i teze prepreke postoje zajedno
    - agent prvo slucajno resava lake prepreke i postepeno dolazi do komplikovanijih ponasanja
    - rade i eksplicitni curriculum gde prepreke postaju teze kako agent napreduje kroz stazu
    - curriculum brze nauci visoke prepreke nego kada su lake i teske nasumicno izmesane
    - kompleksniji environment nekad olaksava learning jer smanjuje prostor za glupa, overfitovana resenja
    - trening na obstacles je dao vecu robustnost i na promene koje nisu bile deo treninga
    - testirali su promene frictiona, incline-a, actuator strength-a i povrsine
    - koriste tri tela: planar walker, quadruped i humanoid
    - sva tela su direct torque-controlled
    - humanoid: 28 DoF i 21 actuated dimension
    - MuJoCo
    - DPPO = Distributed PPO
    - veliki broj workers paralelno skuplja iskustva i racuna gradijente
    - on-policy
    - nije GPU massive parallelism kao legged_gym
    - vise je distributed CPU/workers pristup
    - za humanoid su koristili batch od 128,000 timesteps po update-u u benchmark eksperimentima
    - network za humanoid benchmark: 300 -> 200 -> 100, tanh
    - policy outputuje mean i standard deviation Gaussian distribucije za torque actions
    - observation dele na proprioception i exteroception
    - proprioception: joint angles/velocities, torso velocity, accelerometer, gyroscope i contact senzori
    - humanoid ima i joint torque senzore za donje ekstremitete
    - exteroception: pozicija u odnosu na centar staze + terrain height samples ispred tela
    - poseban terrain network modulira proprioceptive locomotion network
    - ovo je ucilo brze od obicne fully connected mreze gde se sve samo spoji
    - nije bas bez reward engineeringa kako naslov zvuci
    - ipak imaju torque penalty, center-of-track penalty, alive reward i neke pose constraints
    - najbitnije za moj projekat: mozda ne moram posebno da pravim reward za svaki korak preko prepreke
    - dovoljno dobar procedural terrain + curriculum moze sam da izazove takva ponasanja
    - pokreti su funkcionalni, ali izgledaju cudnije i manje prirodno nego kod DeepLoco/DeepMimic



3. 2021 - Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning
    - kod: https://github.com/leggedrobotics/legged_gym
    - MASSIVE paraleleism single gpu, in couple of minutes they practicly train everything, speed run fora, <4min za flat i 20min za hard terain tj uneven
    - ovde je uneven samo stepenice i razliciti rektangualrni objeti bez slobova, bez uneven reljefa, bez drugih vrsta preprka 
    - pise da je sim2real
    - OpenAI’s block reorientation task was trained for up to 14 days and their Rubik’s cube
    solving policy took several months to train - wow
    - Reducing training times using massively parallel
approaches such as presented here can therefore help improve the quality and time-to-deployment
of DRL policies, as a training setup can be iterated on more often in the same time frame. -> WHATS THEIR HARWEAR STACK (GPU: NVIDIA RTX A6000, 48 GB GDDR6
CPU: Intel Core i9-11900K
Parallel simulations: usually 4,096 robots
Training: about 4 minutes on flat terrain and under 20 minutes on rough terrain for 1,500 PPO updates.)
    - on -policy
    - mujoico je napravljen za cpu, zato koristimo mjax koji implementira mujoco kroz gpu
    - lose je kad je ovako podeljeno CPU: simulacija, reward, observacije
    GPU: neuronska mreža i update politike
    - bolje kad je sve na gpu
    - ppo
    - njima epizoda traje 20s
    - resets must be handled carefully and Kad robot padne, reset je pravi kraj i ne računa se buduća vrednost; kad istekne vreme, resetuje se fizički, ali critic nastavlja target pomoću svoje procene
    - Terrain types used for training and testing in simulation. (a) Randomly rough terrain with
    variations of 0:1m. (b) Sloped terrain with an inclination of 25 deg. (c) Stairs with a wid
    - je l ovo hiljadu robota u jednom envu?
    - Previous works have shown the benefits of using an automated curriculum of task difficulty to learn
    complex locomotion policies [28, 29, 16]. Similarly, we find that it is essential to first train the policy
    on less challenging terrain before progressively increasing the complexity.
    - analiziraj ovo u odnosu na svoj model zasto je njihovo toliko brze
    - The proposed curriculum structure is well suited for the massively parallel regime. With thousands
    of robots we can directly use their current progress in the curriculum as the distribution of the
    policy’s performance, and do not need learn it with a generator network [30]. Furthermore, our
    method doesn’t require tuning and is straightforward to implement in a parallel manner with nearzero
    processing cost. We remove the computational overhead of re-sampling and re-generating new
    terrains needed for the particle filter approach.
    - 147 miliona environment timesteps
    -Observations

    Policy receives:

    - base linear and angular velocity
    - projected gravity
    - joint positions and velocities
    - previous actions
    - commanded linear and angular velocity
    - 108 terrain-height measurements around the base

    ## Actions and control

    The policy outputs desired joint positions.

    A PD controller converts them into motor torques:

    \[
    \tau = K_p(q^* - q) - K_d\dot q
    \]

    Therefore, this is **position control through PD**, not direct torque control. :contentReference[oaicite:0]{index=0}

    ## Reward

    \[
    \phi(x)=\exp\left(-\frac{\|x\|^2}{0.25}\right)
    \]

    | Term | Definition | Weight |
    |---|---|---:|
    | Linear velocity tracking | \(\phi(v^*_{b,xy}-v_{b,xy})\) | \(1dt\) |
    | Angular velocity tracking | \(\phi(\omega^*_{b,z}-\omega_{b,z})\) | \(0.5dt\) |
    | Vertical linear velocity | \(-v_{b,z}^2\) | \(4dt\) |
    | Roll/pitch angular velocity | \(-\|\omega_{b,xy}\|^2\) | \(0.05dt\) |
    | Joint motion | \(-\|\ddot q_j\|^2-\|\dot q_j\|^2\) | \(0.001dt\) |
    | Joint torques | \(-\|\tau_j\|^2\) | \(0.00002dt\) |
    | Action rate | \(-\|\dot q_j^*\|^2\) | \(0.25dt\) |
    | Collisions | \(-n_{\text{collision}}\) | \(0.001dt\) |
    | Feet air time | \(\sum_f(t_{\text{air},f}-0.5)\) | \(2dt\) |

    Base contact causes reset. Knee, shank and invalid foot contacts count as collisions. There is no gait phase, reference motion or gait-dependent reward. :contentReference[oaicite:1]{index=1}

    ## Actor and critic

    The paper only describes the policy observation vector and does not state that the critic receives additional privileged observations. Therefore, based strictly on the paper, no separate privileged critic input is specified.

    - ![alt text](image.png)

4. 2022 - ASE: Large-Scale Reusable Adversarial Skill Embeddings for Physically Simulated Characters
    - kod: https://github.com/nv-tlabs/ASE/
    - imitation framework + unsupervised reinforcement learning
    - koristi veliki dataset motion clipova bez biranja jednog konkretnog referentnog pokreta
    - dataset ne mora da bude oznacen ni podeljen po skillovima
    - znaci ne kazes: ovo je trcanje, ovo je udarac, ovo je ustajanje
    - model sam treba da organizuje razlicita ponasanja unutar latentnog prostora
    - uce jedan veliki reusable low-level controller, umesto nove policy od nule za svaki task
    - prvo nauci veliki repertoar skillova, a posle se ti skillovi koriste za konkretne taskove
    - latentni vektor \(z\) predstavlja skill / stil ponasanja
    - policy prima trenutno stanje karaktera i latentni skill:
    
    \[
    \pi(a_t \mid s_t,z)
    \]

    - promenom \(z\) dobijaju se razlicita ponasanja iz iste policy
    - skill nije eksplicitna labela poput `walk`, `run` ili `kick`
    - latent space je continuous, tako da moze da interpolira i pravi prelaze izmedju skillova
    - moguce je dobiti ponasanja koja nisu identicna nijednom pojedinacnom motion clipu
    - Agent dobija nagradu ako zavara discriminator \(D\) -> pokreti izgledaju kao da dolaze iz motion dataseta
    - discriminator poredi tranzicije agenta sa tranzicijama iz motion dataseta:
    
    \[
    (s_t,s_{t+1})
    \]

    - ne poredi samo jednu pozu, nego kako se stanje menja iz jednog trenutka u sledeci
    - tako se uci dinamika i stil pokreta, a ne samo da karakter izgleda dobro u pojedinacnom frame-u
    - cilj je da raspodela tranzicija agenta bude slicna raspodeli tranzicija iz dataseta
    - adversarial objective je povezan sa minimizovanjem Jensen-Shannon divergencije izmedju te dve raspodele
    - prakticno: sto discriminator teze razlikuje agenta od mocapa, pokreti su slicniji motion podacima
    - discriminator reward:
    
    \[
    r_t^{D}=-\log\left(1-D(s_t,s_{t+1})\right)
    \]

    - problem: samo adversarial imitation nije dovoljan
    - bez dodatnog cilja policy moze da ignorise \(z\) i stalno koristi nekoliko najlaksih pokreta
    - to bi bio mode collapse: dataset ima mnogo skillova, ali agent nauci samo mali broj
    - zato maksimalizuju mutual information izmedju tranzicije i latentnog skilla:
    
    \[
    I((s_t,s_{t+1});z)
    \]

    - encoder \(q(z\mid s_t,s_{t+1})\) pokusava da iz izvedenog pokreta pogodi koji je latentni vektor koriscen
    - policy zato dobija dodatnu nagradu:
    
    \[
    \beta\log q(z\mid s_t,s_{t+1})
    \]

    - ako razliciti latentni vektori proizvode isto ponasanje, encoder ne moze da ih razlikuje
    - zato policy mora da napravi razlicite i prepoznatljive skillove za razlicite vrednosti \(z\)
    - znaci imaju dva cilja:
        - pokret mora da izgleda kao da dolazi iz motion dataseta
        - razliciti latentni vektori moraju da proizvode razlicita ponasanja
    - ovo je glavna razlika u odnosu na AMP
    - AMP uglavnom uci jednu policy za odredjeni motion ili manju distribuciju slicnih motiona
    - ASE pokusava da smesti veliki i raznovrstan skup ponasanja u jedan latentni skill space
    - koristi hierarchical RL
    - ASE policy je low-level controller
    - high-level policy ne bira direktno joint actions, nego bira latentni skill \(z\)
    - low-level controller onda pretvara \(z\) u fizicki pokret
    - high-level controller moze da kombinuje skillove kako bi resio novi task
    - primeri downstream taskova:
        - heading: kretanje u zadatom smeru
        - location: dolazak do zadate lokacije
        - reach: dodirivanje zadate mete
        - strike: udaranje mete
        - dribbling i drugi taskovi prikazani u radu
    - task reward moze da bude veoma jednostavan
    - ne mora rucno da se definise kako tacno treba trcati, okrenuti se ili udariti
    - high-level policy dobija task reward, a ASE latent space joj daje vec naucena prirodna ponasanja
    - dobra fora: complex behaviour iz jednostavnog task rewarda jer low-level vec poseduje motor skills
    - koriste PPO
    - on-policy
    - simulator je NVIDIA Isaac Gym
    - simulation i neural network training su na GPU-u
    - massively parallel GPU simulation
    - koriste hiljade paralelnih karaktera
    - navode vise od 10 godina simuliranog iskustva prikupljenog tokom treninga
    - to je simulated experience, naravno ne 10 godina stvarnog wall-clock vremena
    - action je target rotation za zglobove
    - PD controller pretvara target joint rotations u torques
    - znaci position control through PD, nije direktan torque output policy
    - observation ukljucuje stanje tela: pozicije/rotacije delova tela i njihove brzine
    - discriminator ne koristi apsolutnu globalnu poziciju i heading gde nisu bitni
    - time pokret moze da se primeni na razlicitim mestima i u razlicitim smerovima
    - nema eksplicitni gait phase kao DeepLoco/DeepMimic
    - nema pracenje jednog tacnog frame-a iz reference motiona
    - ne mora da zna kom motion clipu trenutno pripada uzorak
    - motion dataset u eksperimentima sadrzi veliki broj razlicitih svakodnevnih i atletskih pokreta
    - koristi AMASS dataset za veliki deo eksperimenata
    - AMASS pokreti se retargetuju na njihov simulated humanoid
    - trenirali su i character sa sword-and-shield datasetom
    - repo daje sword-and-shield motion podatke i pretrained modele
    - recovery states: deo epizoda pocinje iz fallen state-a
    - u implementaciji postoji 10% verovatnoce inicijalizacije u fallen state-u
    - agent zato eksplicitno nauci da ustane umesto da odmah bude resetovan
    - ovo je jako bitno jer se ustajanje posle pada pretvara u deo skill repertoara
    - task u repou se zove `HumanoidAMPGetup`
    - trained model moze da se testira sa `HumanoidPerturb`
    - tada se na karakter bacaju projektili kako bi se proverila robustnost
    - consistent recovery from perturbations: ne samo da imitira lepe pokrete nego moze da povrati balans i nastavi
    - dobijaju prirodne tranzicije izmedju skillova bez rucnog spajanja motion clipova
    - latent interpolation daje postepene promene, a ne naglo prebacivanje animacija
    - rade latent space visualization i vidi se da se slicna ponasanja grupisu
    - npr. razlicite vrste locomotiona mogu biti blizu jedna drugoj, a potpuno drugaciji skillovi dalje
    - ipak latent nema garantovano ljudski razumljivo znacenje
    - ne mozes unapred da znas koji \(z\) znaci trcanje ili udarac
    - high-level policy mora sama da nauci koji delovi latentnog prostora su korisni
    - razlikovanje skilla iz dataseta i necega sto je agent sam napravio nije strogo binarno
    - agent ne bira samo gotov clip
    - on generise novo fizicki validno ponasanje koje kombinuje karakteristike naucene iz dataseta
    - zato moze da sintetise strategiju koja nije direktno snimljena, ali i dalje izgleda kao motion data
    - veliki benefit u odnosu na obicnu imitation policy: isti pretrained model se reuse-uje za mnogo taskova
    - task-specific learning je laksi jer se ne uci osnovna motorika ponovo
    - ogranicenje: kvalitet skillova potpuno zavisi od motion dataseta
    - ako dataset nema neku vrstu ponasanja, latent space verovatno nece imati dobar prior za nju
    - ne garantuje da ce pokriti svaki motion clip jednako dobro
    - jednostavniji i cesci pokreti mogu dominirati nad retkim i komplikovanim pokretima
    - mutual information smanjuje mode collapse, ali ga ne resava savrseno
    - task-specific high-level controller i dalje zahteva dodatni RL trening
    - nije zero-shot resavanje novih taskova
    - pretrained ASE controller je reusable, ali novi HLC mora da nauci kako da koristi latent space
    - bitno za moj projekat: mogao bih prvo da naucim reusable locomotion latent space iz vise hodova
    - onda joystick policy ne bi direktno upravljala sa 18 zglobova
    - joystick/high-level policy bi birala latentni skill, a ASE low-level policy bi pravila pokret
    - ovo bi moglo da omoguci razlicite vrste hoda, okretanje, ubrzavanje i recovery u istoj policy
    - ali ASE je mnogo komplikovaniji od obicnog PPO walker-a: discriminator + encoder + policy + kasnije HLC
    - zahteva veliki i kvalitetno retargetovan motion dataset
    - repo je sada oznacen kao deprecated
    - autori preporucuju noviji MimicKit za savremeniju implementaciju


6. 2018 - DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills
    - kod original: https://github.com/xbpeng/DeepMimic 
    - Još jedna stvar koja deluje korisno je Multi-clip reward pored RSI i ET
    - Our policies will be trained using the proximal policy optimization
    algorithm [Schulman et al. 2017], which has demonstrated stateof-
    the-art results on a number of challenging control problems.
    - phase variable ϕ ∈ [0, 1] is also included among the state features.
    - ϕ = 0 denotes the start of a motion, and ϕ = 1 denotes the end.
    - spherical joints are represented in axis-angle form
    - revolute joints are represented by scalar rotation angles (sta ovo znaci?)
    - PD controllers have been shown to improve performance and learning speed for certain motion control tasks [Peng et al. 2017b]. (ovo moze da ti bude citat)
    - why relu?
        - The
    heightmap H is processed by 3 convolutional layers with 16 8x8 filters,
    32 4x4 filters, and 32 4x4 filters. The feature maps are then processed by
    64 fully-connected units. The resulting features are concatenated with the
    input state s and goal д and processed by by two fully-connected layer with
    1024 and 512 units. The output μ(s) is produced by a layer of linear units.
    ReLU activations are used for all hidden layers.
        - The policy is updated using gradients computed from the
    surrogate objective, with advantages At computed using GAE(λ)
    [Schulman et al. 2015b].
    - Since most formulations assume an unknown MDP, the agent
is required to use its interactions with the environment to infer the
structure of the MDP and discover high value states that it should
endeavor to reach. A number of algorithmic improvements have
been proposed to improve exploration, such as using metrics for
novelty or information gain [Bellemare et al. 2016; Fu et al. 2017;
Houthooft et al. 2016]. However, less attention has been placed on
the structure of the episodes during training and their potential as
a mechanism to guide exploration.
    - The initial state distribution p(s0) determines the states in which an
agent begins each episode. A common choice for p(s0) is to always
place the agent in a fixed state. However, consider the task of imitating
a desired motion. A simple strategy is to initialize the character
to the starting state of the motion, and allow it to proceed towards
the end of the motion over the course of an episode.
 - An episode terminates either after a fixed period of time, or when
certain termination conditions have been triggered. (dodaj kolonu early termiantion contition) For locomotion,
a common condition for early termination (ET) is the detection
of a fall. falling below
a height threshold
 - single policy for a collection of clips. But requiring a network to
learn multiple skills jointly can be challenging as the number of skills
increases, and can result in the policy failing to learn any of the skills
adequately. An alternative is to adopt a divide-and-conquer strategy,
where separate policies are trained to perform different skills, and
then integrated together into a composite policy. Since the value
function provides an estimate of a policy’s expected performance in
a particular state, the value functions can be leveraged to determine
the most appropriate skill to execute in a given state. Given a set of
policies and their value functions {Vi (s), πi (a|s)}k
i=1, a composite
policy Π(a|s) can be constructed using a Boltzmann distribution


5. 2021 - AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control
    - kod: https://github.com/xbpeng/MimicKit
    - Unlike standard tracking objectives, which measure pose similarity
with respect to a specific reference motion, the motion prior returns
a general score indicating the similarity of the character’s motion
to the motions depicted in the dataset, without explicitly comparing
to a particular motion clip. Given a motion dataset, the motion
prior is trained using the GAIL framework to predict whether a
state transition (s𝑡 , s𝑡+1) is a real sample from the dataset or a fake
sample produced by the character.
    - adversarial RL techniques are
known to be highly unstable. In the following sections, we discuss
a number of design decisions to stabilize the training process and
produce higher fidelity results.
    - adversarial imitation learning + reinforcement learning
    - glavna ideja: odvojiti **sta agent treba da uradi** od **kako pokret treba da izgleda**
    - task reward govori sta treba da uradi, npr. idi napred, dodji do mete, udari metu
    - motion dataset definise stil, tj. kako ti pokreti treba da izgledaju
    - ukupni reward je kombinacija:
    
    \[
    r_t = w_G r_t^G + w_S r_t^S
    \]

    - \(r_t^G\) = task reward
    - \(r_t^S\) = style reward koji dolazi od discriminator-a
    - za razliku od standardnog motion trackinga, ne poredi se sa jednim tacno odredjenim reference frame-om ili clipom
    - nema unapred izabranog motion clipa koji agent mora trenutno da prati
    - nema potrebe da se rucno pravi motion selector ili planner koji bira walk, jump, roll itd.
    - dataset moze da bude neuredjen skup motion clipova bez labela i bez rucno definisanih prelaza
    - discriminator dobija tranziciju:
    
    \[
    (s_t,s_{t+1})
    \]

    - zatim pokusava da odredi da li je tranzicija:
        - pravi uzorak iz motion dataseta
        - ili fake pokret koji je proizvela policy
    - agent dobija veci style reward sto discriminator vise veruje da pokret dolazi iz dataseta
    - nije dovoljno da jedna poza izgleda dobro
    - i promena izmedju dve poze mora da izgleda kao pravi pokret
    - zato discriminator posmatra state transitions, a ne samo pojedinacne states
    - prakticno je GAIL/GAN princip primenjen na fizicki simulirane pokrete
    - policy pokusava da zavara discriminator
    - discriminator pokusava da razlikuje mocap od policy pokreta
    - kada trening uspe, raspodela pokreta agenta postaje slicna raspodeli pokreta iz motion dataseta
    - motion prior nije klasicni probabilisticki model koji direktno generise pokret
    - ovde motion prior zapravo daje reward koji ocenjuje koliko pokret pripada stilu dataseta
    - veoma bitna stvar: task reward i style reward treniraju policy zajedno
    - nije prvo cista imitacija pa posle potpuno odvojeni fine-tuning
    - policy tokom treninga istovremeno uci da zavrsi task i da se krece prirodno
    - primer: obstacle course task reward moze samo da nagradjuje napredovanje
    - dataset moze da sadrzi running, jumping i rolling
    - AMP sam bira kada je koji pokret koristan
    - moze automatski da kombinuje vise skillova iz dataseta u jednom tasku
    - npr. trcanje -> skok preko prepreke -> kolut -> ponovno trcanje
    - ti prelazi ne moraju eksplicitno da postoje kao jedan motion clip
    - policy moze da interpolira i generalizuje izmedju motion clipova
    - zato nije samo playback ili motion matching
    - nema eksplicitnog phase variable-a kao DeepMimic
    - nema frame-by-frame pracenja reference motiona
    - nema rucno napravljenih pose, velocity, end-effector i COM imitation rewardova
    - DeepMimic reward mora rucno da kombinuje slicnost poza, brzina zglobova, end-effectora i centra mase
    - AMP discriminator sam uci koje karakteristike razlikuju dobre pokrete od losih
    - ovo dosta smanjuje rucni reward engineering
    - ipak task reward i dalje mora da se napravi za konkretan zadatak
    - znaci AMP ne uklanja reward engineering potpuno
    - uklanja najveci deo rucnog **style/imitation rewarda**
    - adversarial RL je nestabilan
    - discriminator moze da postane previse dobar i onda policy dobija skoro beskoristan reward
    - moze i da nauci pogresne, trivijalne karakteristike po kojima razlikuje mocap od policy pokreta
    - zato su morali da uvedu vise stabilizacionih tehnika
    - koriste least-squares discriminator objective umesto standardnog binary cross-entropy GAN objective-a
    - real transitions treba da imaju output \(+1\)
    - policy/fake transitions treba da imaju output \(-1\)
    - discriminator loss otprilike:
    
    \[
    \mathcal{L}_D =
    \mathbb{E}_{d^{\mathcal{M}}}
    \left[(D(s_t,s_{t+1})-1)^2\right]
    +
    \mathbb{E}_{d^\pi}
    \left[(D(s_t,s_{t+1})+1)^2\right]
    \]

    - least-squares objective daje stabilnije i korisnije gradijente od klasicnog GAN loss-a
    - style reward se racuna iz discriminator outputa:
    
    \[
    r_t^S =
    \max\left[
    0,\,
    1-\frac{1}{4}(D(s_t,s_{t+1})-1)^2
    \right]
    \]

    - reward je ogranicen izmedju 0 i 1
    - najbolji reward je kada discriminator outputuje vrednost blizu \(1\), tj. smatra pokret realnim
    - koriste gradient penalty
    - gradient penalty tera discriminator da bude gladak oko motion-data uzoraka
    - bez toga discriminator moze da napravi veoma ostru granicu i destabilizuje policy learning
    - gradient penalty se primenjuje na gradijent discriminator-a u odnosu na real motion samples
    - koriste replay buffer za policy transitions pri treniranju discriminator-a
    - discriminator zato ne vidi samo najnovije pokrete policy
    - replay buffer smanjuje nagle promene distribucije fake podataka
    - ovo je zanimljivo jer je PPO on-policy, ali discriminator ipak koristi replay buffer
    - policy update je i dalje PPO/on-policy
    - discriminator training nije ogranicen samo na trenutni PPO rollout
    - koriste normalization ulaza discriminator-a
    - motion features sa potpuno razlicitim skalama bi inace pravile nestabilan trening
    - koriste weight decay za discriminator
    - cilj je da se discriminator ne overfituje na trenutni motion dataset i trenutnu policy
    - ogranicavaju discriminator logite/reward kako reward ne bi eksplodirao
    - bitno je pravilno balansirati task i style reward
    - ako je style reward previse jak, agent izgleda prirodno ali moze da ignorise task
    - ako je task reward previse jak, agent zavrsi task koristeci cudne i neprirodne pokrete
    - policy moze da nauci pokrete koji nisu identicni mocap clipovima, ali i dalje pripadaju istom stilu
    - ovo je velika razlika u odnosu na striktno tracking-based imitation
    - agent ima slobodu da prilagodi pokret fizici, preprekama i tasku
    - style dataset moze da sadrzi samo relevantne demonstracije, bez task-specific anotacija
    - testirali su humanoid, dog, dragon i druge character modele
    - taskovi ukljucuju:
        - target heading
        - target location
        - strike
        - throwing
        - obstacle course
        - locomotion po razlicitim terenima
    - isti framework radi sa veoma razlicitim anatomijama i stilovima
    - koriste PPO
    - on-policy
    - actor i critic su MLP mreze
    - simulator u originalnom radu je Isaac Gym
    - GPU-accelerated massively parallel simulation
    - koriste veliki broj paralelnih environmenta
    - policy outputuje target joint positions
    - PD controller zatim racuna torques
    - znaci position control kroz PD, nije direct torque control
    - humanoid policy radi na 30 Hz
    - fizika se simulira na visoj frekvenciji sa vise simulation substeps po policy action-u
    - observation uglavnom sadrzi:
        - relativne pozicije delova tela
        - relativne rotacije delova tela
        - linearne brzine
        - angularne brzine
        - task-specific informacije
    - globalna horizontalna pozicija nije potrebna za style discriminator
    - globalni heading se uklanja kada nije bitan za stil
    - tako discriminator ocenjuje oblik pokreta, a ne gde se karakter nalazi u svetu
    - discriminator features ne moraju biti iste kao policy observation
    - mogu da mu daju samo informacije relevantne za prepoznavanje stila
    - pocetna stanja se uzorkuju iz motion dataseta
    - agent zato pocinje iz razlicitih poza i delova pokreta
    - to olaksava ucenje i povecava pokrivenost motion distribucije
    - koriste i random state initialization, slicno DeepMimic-u
    - policy mora da nastavi pokret iz razlicitih stanja, a ne samo iz jedne pocetne stojece poze
    - AMP moze da pravi prirodne tranzicije izmedju razlicitih pokreta bez eksplicitnog transition dataseta
    - autori porede AMP sa hand-designed imitation objective-om
    - kvalitet pokreta je slican tracking-based metodama, ali AMP zahteva mnogo manje specificnog reward designa
    - AMP je fleksibilniji kada dataset ima veliki broj razlicitih clipova
    - standardni tracking pristup tada mora nekako da odredi koji clip i koji frame treba pratiti
    - AMP samo proverava da li trenutna tranzicija izgleda kao deo ukupnog motion dataseta
    - ogranicenje: discriminator ne garantuje da ce sva ponasanja iz dataseta biti naucena
    - policy koristi ona ponasanja koja su korisna za task
    - retki ili nepotrebni motion clipovi mogu biti ignorisani
    - nema eksplicitni latent \(z\) za izbor skilla kao ASE
    - AMP nema direktan mehanizam da zahtevamo odredjeni skill iz velikog dataseta
    - skill selection je implicitno odredjen task rewardom i trenutnim stanjem
    - ASE je kasnije dodat upravo da bi napravio eksplicitan latentni skill space
    - AMP: jedna policy uci task i koristi motion prior da zadrzi stil
    - ASE: prvo uci veliki latentni repertoar reusable skillova, pa HLC bira skill \(z\)
    - AMP je jednostavniji od ASE jer nema encoder, mutual-information objective ni poseban high-level controller
    - ali je manje reusable ako se promeni task
    - za novi task se uglavnom trenira nova AMP policy sa novim task rewardom
    - veoma zavisi od kvaliteta motion dataseta
    - los retargeting, neizvodljive poze ili veliki mismatch anatomije mogu da pokvare discriminator i policy
    - discriminator moze da nagradi vizuelno slican pokret koji ipak ne predstavlja tacno zeljenu semantiku
    - on uci statistiku motion podataka, ne razume da li agent zaista "hoda", "trci" ili "udara"
    - bitno za moj projekat: umesto rucnog reference tracking rewarda mogao bih da imam:
        - joystick velocity tracking kao task reward
        - AMP discriminator reward kao style reward
    - tako policy ne bi morala da prati jednu tacnu BVH sekvencu i phase
    - mogla bi slobodnije da prilagodi korake promeni joystick komande i perturbacijama
    - ovo bi verovatno bilo bolje za menjanje pravca i brzine nego strogo pracenje jednog gait cycle-a
    - ali zahteva vise motion podataka koji pokrivaju hodanje, skretanje, ubrzavanje, usporavanje i recovery
    - moj trenutni jedan BVH hod verovatno nije dovoljno raznovrstan da iskoristi glavnu prednost AMP-a
    - ako dataset sadrzi samo jednu vrstu hoda, AMP bi uglavnom postao komplikovaniji nacin da se nametne isti stil
    - potencijalno dobar kompromis: task reward za joystick komandu + AMP samo kao soft motion prior

1. 2026 - Hiking in the Wild: A Scalable Perceptive Parkour Framework for Humanoids
    - kod: https://github.com/project-instinct/InstinctLab
    - projekat: https://project-instinct.github.io/hiking-in-the-wild/
    - end-to-end perceptive locomotion: raw depth image + proprioception direktno u joint actions
    - nema elevation map, external localization ni poseban planner
    - single-stage RL, PPO
    - zero-shot sim2real na full-size humanoidu
    - do 2.5 m/s u realnom svetu
    - depth camera radi do 60 Hz
    - koristi MoE arhitekturu jer jedna policy mora da pokrije mnogo razlicitih terena i skillova
    - observation: angular velocity, projected gravity, commands, joint positions/velocities, previous action i depth history
    - action: 29 target joint positions, posle PD controller pravi torques
    - position control preko PD, nije direct torque policy
    - koristi AMP motion prior da pokreti ostanu prirodniji
    - tereni: stepenice, slope, neravna trava, kamenje i discrete gaps
    - automatically detected edges across arbitrary terrain meshes
    - Foot Volume Points: virtuelne tacke unutar stopala
    - kaznjavaju kontakt/penetraciju tih tacaka sa ivicama
    - tako agent nauci da celo stopalo postavi na ravnu povrsinu, a ne pola stopala na ivicu
    - ovo smanjuje slippage i padove u realnom svetu
    - Flat Patch Sampling automatski nalazi ravne i fizicki dostupne target pozicije
    - velocity commands se generisu prema relativnoj poziciji targeta
    - resava reward hacking gde agent vrti telo u mestu umesto da prelazi prepreke
    - depth simulacija koristi GPU ray-casting preko NVIDIA Warp-a
    - dodaju realne depth noise/artifacte radi sim2real transfera
    - temporal depth history je bitan; jedan depth frame daje losije rezultate
    - termination:
        - time-out
        - izlazak iz granica terena
        - illegal torso contact
        - unstable orientation
        - preniska root visina
    - ogranicenje: samo jedna forward-facing kamera
    - zbog toga prakticno nema dobro backward ni lateral kretanje
    - navode i mode collapse kada jedna policy istovremeno uci previse terena i gait modova
    - bitno za moj projekat: ovde perception ne rekonstruiše mapu, nego direktno utice na locomotion policy
    - edge penalty je posebno zanimljiv za moj problem kontakta stopala, klizanja i losih footholdova