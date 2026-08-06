# MJX, Brax i MuJoCo Playground - kratka tura kroz projekat

Ovaj projekat ima tri sloja:

1. **MJX** je simulator, tj. JAX/GPU varijanta MuJoCo fizike.
2. **MuJoCo Playground** daje format environment-a i wrapper-e za robot learning.
3. **Brax** ovde najvise koristimo kao RL/training biblioteku, posebno PPO.

Najkrace: nas kod definise humanoidni model, observacije, nagrade i reset/step
logiku; MJX izvrsava fiziku; Brax PPO trenira politiku nad velikim brojem
paralelnih environment-a.

## Kako objasniti razliku

**MuJoCo** je osnovni physics engine i MJCF/XML format za model robota. Dobar je
za tacnu CPU simulaciju, viewer i debugging.

**MJX** uzima MuJoCo model i stavlja ga u JAX svet:

- `mjx.put_model(...)` kopira/konvertuje MuJoCo model u MJX model,
- `mjx_env.make_data(...)` ili `mjx.make_data(...)` pravi stanje simulacije,
- `mjx.forward(...)` racuna konzistentno pocetno stanje,
- `mjx.step(...)` pomera fiziku jedan mali timestep,
- `mjx.get_data(...)` vraca MJX stanje nazad u obican MuJoCo `MjData` za viewer.

MJX je najkorisniji kada treniramo stotine ili hiljade istih scena paralelno.
Za jednu scenu MuJoCo CPU moze biti brzi i jednostavniji, ali za RL trening MJX
dobija smisao jer se kombinuje sa `jax.jit`, `jax.vmap` i GPU-om.

**MuJoCo Playground** je sloj koji kaze: environment treba da izgleda kao
`MjxEnv`, da ima `reset`, `step`, `obs`, `reward`, `done`, `metrics` i `info`.
Playground takodje ima gotove locomotion env-ove i wrapper-e za trening.

**Brax** u ovom projektu nije glavni simulator. Koristimo `brax.training`,
posebno PPO:

- pravi policy/value mreze,
- skuplja rollout-e,
- racuna PPO loss,
- optimizuje parametre,
- snima checkpoint-e.

## Glavni tok kroz nas projekat

### 1. Model/XML

Fajl: `biomechanics_model.py`

Najbitnije funkcije:

- `build_trainable_scene_xml(...)` pravi/cachira trainable XML.
- `ensure_option(...)` postavlja timestep i solver opcije.
- `add_terrain(...)` bira flat ili rough terrain.
- `add_stable_foot_contacts(...)` sredjuje sole kontakte za stopala.
- `add_actuators(...)` dodaje position aktuatore koje policy kontrolise.
- `validate_xml(...)` ucita XML kroz MuJoCo da se greske uhvate rano.

Objasnjenje za koleginicu: ovde pravimo fizički svet. Pre nego sto RL uopste
krene, moramo imati MuJoCo XML koji ima teren, zglobove, kontakte i aktuatore.

### 2. Environment

Fajl: `biomechanics_env.py`

Najbitnije:

- `BiomechanicsJoystickEnv.__init__(...)`
- `reset(...)`
- `step(...)`
- `sample_command(...)`
- `step_with_joint_torque_injection(...)`
- `_get_obs(...)`
- `_get_reward(...)`
- `_get_done(...)`
- `_get_done_reasons(...)`
- `_foot_contact(...)`
- `_get_foot_slip_cost(...)`
- `_get_reference_gait_reward(...)`
- `_get_reference_velocity_reward(...)`

Ovo je srce projekta. `reset()` napravi pocetno stanje, uzorkuje joystick
komandu i vrati `mjx_env.State`. `step()` primi akciju politike, pretvori je u
targete aktuatora, izvrsi nekoliko `mjx.step(...)` substep-ova, pa izracuna
novi observation, reward, done i metrics.

Mentalni model:

```text
policy observation -> policy action -> motor target -> MJX physics step
                  -> new state -> reward/done/metrics -> PPO update
```

### 3. Trening

Fajl: `train.py`

Najbitnije:

- `make_environment(...)` pravi nas `BiomechanicsJoystickEnv`.
- `make_ppo_config(...)` uzima default PPO config i CLI override-e.
- `make_network_factory(...)` pravi Brax PPO mreze.
- `wrap_biomechanics_training(...)` dodaje vectorization, episode wrapper i reset.
- `BiomechanicsVmapWrapper` radi `jax.vmap` preko vise env-ova.
- `PerEpisodeDomainRandomizationVmapWrapper` bira randomizovan MJX model po epizodi.
- `ConditionalAutoResetWrapper` resetuje samo zavrsene epizode.
- `debug_preflight(...)` proverava reset, eager step i JIT step.
- `run_training(...)` zove `ppo.train(...)`.

Objasnjenje: trening fajl ne implementira PPO od nule. On pripremi env,
konfiguraciju, checkpoint putanje, domain randomization i wrapper-e, pa prepusti
Brax-u da trenira.

### 4. Evaluacija/checkpoint

Fajl: `evaluate.py`

Najbitnije:

- `load_ppo_policy(...)` ucita checkpoint i napravi inference policy.
- `load_ppo_networks(...)` rekonstruise policy/value arhitekturu.
- `validate_observation_compatibility(...)` proveri da checkpoint odgovara env-u.
- `set_command(...)` rucno upise joystick komandu u state i observation.
- `simulation_step(...)` je JIT-ovan policy + env korak.
- `inspect_policy(...)` pusta headless rollout i meri stabilnost.
- `update_viewer_data(...)` prebaci MJX state u MuJoCo viewer.

Objasnjenje: evaluacija je odvojena od treninga. Tu proveravamo da li politika
stvarno hoda, prati komandu i ne pada, umesto da gledamo samo training reward.

### 5. BVH reference

Fajl: `bvh_reference.py`

Najbitnije:

- `load_bvh_references(...)` ucita vise BVH klipova i paduje ih u static-shape tensor.
- `load_bvh_reference(...)` retargetuje BVH na nase aktuatore.
- `_target_velocities(...)` pravi reference brzine zglobova.
- `_parse_bvh(...)` minimalno parsira BVH.

Objasnjenje: BVH nije simulator. To je dodatni motion prior. Environment moze
da nagradi politiku kada su poze/brzine nogu slicne referentnom hodu.

## Funkcije koje obavezno treba da razume

Ako ima malo vremena, neka prodje ovim redom:

1. `config.default_biomechanics_env_config`
2. `config.default_biomechanics_ppo_config`
3. `train.make_environment`
4. `biomechanics_env.BiomechanicsJoystickEnv.__init__`
5. `biomechanics_env.BiomechanicsJoystickEnv.reset`
6. `biomechanics_env.BiomechanicsJoystickEnv.step`
7. `biomechanics_env.BiomechanicsJoystickEnv._get_obs`
8. `biomechanics_env.BiomechanicsJoystickEnv._get_reward`
9. `train.wrap_biomechanics_training`
10. `train.run_training`
11. `evaluate.load_ppo_policy`
12. `evaluate.simulation_step`

## Mini demo redosled

1. Otvori `README.md` i objasni cilj projekta.
2. Otvori `biomechanics_model.py` i pokazi kako se pravi trainable XML.
3. Otvori `biomechanics_env.py` i pokazi `__init__`, `reset`, `step`.
4. U `step()` posebno pokazi gde akcija postaje `motor_targets` i gde se zove
   `mjx.step(...)`.
5. Pokazi `_get_obs(...)`: sta policy vidi.
6. Pokazi `_get_reward(...)`: sta policy pokusava da maksimizuje.
7. Otvori `train.py` i pokazi da `run_training(...)` zavrsava sa `ppo.train(...)`.
8. Otvori `evaluate.py` i pokazi kako se checkpoint pretvara u inference policy.

## Recenica za uvod

"MuJoCo nam opisuje telo i fiziku, MJX tu fiziku izvrsava u JAX-u na GPU-u,
MuJoCo Playground daje standardni robotics environment interfejs, a Brax PPO
trenira neuralnu politiku koja iz observacija bira akcije za aktuatore."

## Prakticne napomene

- MJX trazi JAX-friendly kod: izbegavati Python side-effecte u `step()` hot path-u.
- Shape-ovi treba da budu stabilni zbog `jax.jit`; zato se BVH klipovi paduju.
- `info` nosi stanje epizode koje nije direktno physics data: command, RNG,
  gait phase, poslednja akcija, poslednja pozicija stopala.
- `metrics` nisu samo za PPO; sluze za debugging i analizu kvaliteta hoda.
- Reward treba gledati zajedno sa survival, torso-up, foot-slip i tracking
  metrikama, jer visok reward moze da sakrije lose ponasanje.

## Izvori za terminologiju

- MuJoCo MJX dokumentacija: https://mujoco.readthedocs.io/en/latest/mjx.html
- Brax README: https://github.com/google/brax
- MuJoCo Playground README: https://github.com/google-deepmind/mujoco_playground
