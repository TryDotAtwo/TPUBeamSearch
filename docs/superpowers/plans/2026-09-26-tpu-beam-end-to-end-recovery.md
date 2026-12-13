# TPU beam: сквозная реализация и приёмка — восстановленный рабочий план

> **Для исполняющего агента:** выполнять последовательно и inline, без субагентов, с `superpowers:executing-plans`. Этот план подготовлен по прямому запросу Ивана для основного чата. Сначала перечитать актуальные исходники и diff; шаги ниже не отменяют уже выполненную работу.

**Цель:** закончить Pallas TPU beam по исходному MultiGPUBeamSearch, подтвердить CUDA/8-TPU multi-depth replay на одинаковых scores, затем actual inference и измеренную скорость полного caller.

**Архитектура:** собрать ограниченный по памяти последовательный caller, который реально владеет состоянием, публикацией и фазами scratch. Заменять диагностические узкие места масштабируемыми Pallas kernels с сохранением тех же контрактов. После последовательной приёмки вводить перекрытие DMA/compute с доказанными зависимостями и профилем.

**Стек:** Python, JAX/Pallas, проверенный TPU runtime; NumPy и CPU C++ для независимых оракулов; CUDA reference из зафиксированных read-only исходников.

**Спецификация:** `docs/TPU_ARCHITECTURE.md`, `docs/TPU_PORT_LEDGER.md`, актуальные superseding sections `D:/100XH100/ARCHITECTURE_NEED.md`. Исторические основания и 17 findings: `docs/research/2026-09-26-side-audit-recovery.md`.

**Срез восстановления:** при начале чтения HEAD был `76e5f16`; в процессе основной агент создал `08e0ae9807cf7742d5ef13b24349c6c9a461411b`. Это активный общий checkout. План не требует откатывать его работу.

## Общие ограничения

- Одна Kaggle TPU session. Проверять живой статус непосредственно перед новым запуском; QUEUED/RUNNING не отменять и не дублировать.
- Исходники сначала в согласованном GitHub, launcher использует конкретный публичный SHA и проверяет чистоту checkout.
- `D:/100XH100` только читать. Не менять BN, `exact_split`/defaults, Karing, секреты и несвязанные артефакты.
- Логические состояния uint8; persistent width кратна 16 и содержит место для response index; kernel width отдельная. Frontier padding полностью нулевой.
- Hash128, parent64, score32 и route32 сохраняются в восьми uint32 SoA planes. Никаких float-промежуточных идентификаторов.
- No spill, no shard top-k, no silent truncation. Overflow — согласованная ошибка.
- Goal bypass pruning; K1/K2 и исходный порядок BFS suffix обязательны для окончательной приёмки.
- Runtime geometry охватывает профили 120/24 и 150/30, физические capacity, logical counts, shards, bins, buffers и lifetimes.
- CPU/interpreter, physical compile, physical execution, actual eight-way sharding, integration и speed — отдельные уровни доказательства.
- Не подменять итоговый GPU/TPU replay CPU C++ oracle или отдельным response/packing тестом.

## Что уже выполнено и не требует повторного исправления

- F1: ring oracle epoch completion/duplicate start исправлены `ead4207` и `76e5f16`. Сохранить тесты reuse при незавершённом другом slot; произвольный serial retirement barrier может сломать корректное перекрытие.
- F2: проверка source rank каждой history entry, включая root, исправлена `ead4207`; depth=1 не читает предыдущий слой.
- F15: strict response validator уже есть в `benchmarks/beam_response_epoch_probe.py::validate_epoch`, commit `d5c8a45`; тесты `tests/test_beam_response_epoch_validation.py`. Не создавать дублирующий validator без необходимости.
- Initial packing review: all-live 8×8, полные uint32, shape/dtype/hash, отдельные Ref loads, clean SHA и отказ от reuse output dir уже учтены.
- F16: `08e0ae9` добавил `STATE_KERNEL_LEN`, `beam_state_width_bridge.py` и локальную 150/30 materialization composition. Это частичное закрытие: физическая компиляция, scatter/publication и real caller ещё требуют доказательства.

## Review focus

1. Ошибка последнего непустого либо пустого epoch: frontier/history всех ranks остаются прежними.
2. Slot reuse, задержанный consumer и устаревшая generation: source не затирается до send completion, destination — до consume/ACK.
3. 150 → 160 → 256 → 160: response index сохраняется до декодирования и обнуляется перед frontier publication; все остальные хвосты нейтральны.
4. Duplicates между batches/ranks/A-B, ties, exact cap и пустые ranks: сохраняются source winners, balance и history.
5. Capacity/counter overflow, поздний fatal и смена scratch phase: отказ до публикации с завершённым общим collective tail.

Проверки этих пяти условий закреплены за задачами 1, 3, 4, 6 и 8 ниже. Открытые исследовательские решения не закрывать ослаблением критерия.

## Задача 0. Завершить текущую аппаратную цепочку

**Файлы:** существующие `benchmarks/beam_production_packing_execution.py`, `benchmarks/beam_response_followup_bundle.py`, `benchmarks/beam_response_epoch_probe.py`, оба launcher; отчёты в отдельных `test_results/` каталогах.

**Вход:** private `trydotatwo/tpu-beam-production-packing-execution` V1, source `e71c92261811961307d3f2c13d93f36ad45d6a06`, launcher `1f0f0f5`.
**Выход:** достоверная приёмка 32-plane production packing и затем routing-only response composition.

- [ ] Прочитать фактический статус. При QUEUED/RUNNING сохранить текущий запуск; работать над независимыми задачами плана.
- [ ] При terminal скачать весь output/log в `test_results/production_packing_execution_v1/`; сопоставить JSON с source/runtime/device inventory и реальной sharding, проверить mixed/all-live и каждое устройство/peer.
- [ ] Принимать 32 production planes отдельно от 35 stress. COMPLETE не означает exact. Compile rejection не имеет latency.
- [ ] При primary32 exact и свободном slot запустить существующий conditional response launcher, source `d5c8a45f02a9a71e05da2f5584c887fbf968bda3`, launcher `b4a0d13`, если актуальный repo не содержит последующей обоснованной версии.
- [ ] Проверить последовательность packing compile → composition compile → 11 fixtures / 33 epochs; сохранить все returncodes, partial JSON/log/MLIR/HLO, ожидаемые причины skip.
- [ ] Любой дефект: воспроизведение → named failing test → минимальная правка → scoped verification → новый SHA. Не перезаписывать исторический output исправленной схемой валидации.
- [ ] Опубликовать отчёт с точным scope; переход к transaction зависит от выполнения, а не только компиляции.

Локальная контрольная команда: `python -m pytest -q tests/test_beam_production_packing_execution.py tests/test_beam_response_followup_bundle.py tests/test_beam_response_epoch_validation.py`.
Этот gate проверяет routing, но не доказывает корректный target coverage/history commit.

## Задача 1. Закончить geometry и compact/kernel bridge

**Файлы:** переиспользовать `beam_types.py`, `beam_state_width_bridge.py`, `beam_scratch.py`; добавить при необходимости `beam_runtime_contract.py`; тесты `test_beam_state_width_bridge.py`, новый `test_beam_runtime_contract.py`.

**Интерфейсы:** сохранять фактические `pallas_expand_state_rows(..., kernel_width=...)`, `pallas_compact_state_rows(..., storage_width=...)`, `pallas_expand_generator_rows(...)`. Не вводить вторую несовместимую версию с `tile_width`. `BeamRuntimeConfig` должен задавать storage, logical_shards, resident_capacity, stream_batch, exchange_capacity, score_scale/max_q, K1/K2, solved_capacity; `validate_runtime_config(config)` возвращает проверенные размеры и байтовый бюджет.

- [ ] Проверить текущий diff/commit 08e0ae9, не переписывать уже работающий мост.
- [ ] Добавить тест `test_compact_frontier_publication_clears_response_index`: poison bytes [STATE_LEN:STATE_LEN+4] обязаны стать нулём после unpack/scatter/compact для frontier; wire roundtrip обязан сохранить их.
- [ ] Добавить `test_compact_materialize_scatter_preserves_unselected_rows` для 120/24 и 150/30; target permutation, непустые высокие байты target, частичный logical count при padded capacity.
- [ ] Добавить отказ для несовместимых capacity/shard/bins границ выбранных kernels до allocation/JIT. Проверить uint32/uint64 overflow независимыми целочисленными ожиданиями.
- [ ] После RED выполнить минимальную интеграцию. Нынешний `pallas_compact_state_rows` сохраняет четыре index bytes: это корректно для response wire, но само по себе не обеспечивает нулевой frontier tail.
- [ ] Учесть conversion scratch и трафик; не называть расширение всего frontier бесплатным. Для production предпочесть ограниченную staging-конверсию либо обосновать allocation.
- [ ] Добавить bridge+materialize+scatter в следующий разрешённый physical bundle; проверять Mosaic layout и actual bytes отдельно от interpreter.

**Приёмка:** исходное логическое состояние/ходы/индексы сохранены; опубликованное состояние имеет нулевой padding; physical memory report подтверждает выбранный бюджет.

## Задача 2. Закрепить reference, scores и порядок replay

**Файлы:** существующие `tests/beam_source_oracle.cpp`, `tests/build_beam_source_oracle.cmd`; новые `benchmarks/beam_trace_schema.py`, `benchmarks/beam_replay_fixture.py`, соответствующие тесты и source manifest.

**Интерфейс:** `ReplayFixture` содержит puzzle/generators, initial frontier, exact uint32 score table, schedule, expected trace; `StageTrace` содержит depth/rank/stage, valid_count, threshold generation/value, metadata, ownership, histogram generation, final cap/ties/balance, frontier/history/error hashes.

- [ ] Зафиксировать релевантные CUDA файлы, defines, compiler и binary hash. Dirty reference checkout требует content hashes/diff; HEAD недостаточен.
- [ ] Ввести обязательный режим source oracle, в котором отсутствующий/устаревший executable даёт FAIL, а не skip. Обычный optional developer режим можно сохранить.
- [ ] RED: zero hash/parent, parent high word, score ties, duplicate в разных batches/A-B, empty ranks, capacity+1, first-solve path; ожидаемые результаты брать из независимого reference.
- [ ] Закрепить одинаковые batch/arrival/S4/S5 schedule для первого строгого сравнения. Отдельно описать допустимую эквивалентность порядка будущего async режима до измерений.
- [ ] Формировать first-divergence report, сохраняющий первый различающийся stage и оба полного набора входов.
- [ ] Получить CPU source parity; оставить physical CUDA capture отдельным обязательством задачи 9.

**Приёмка:** воспроизводимые fixed-score fixtures с проверяемым происхождением. Восстановленный аудит содержит лишь timeout вопроса эксперту о schedule parity; не ссылаться на него как на полученный ответ.

## Задача 3. Единая транзакция final frontier/history

**Файлы:** `beam_final_agreement.py`, `beam_history.py`, новый `beam_final_publication.py`; переиспользовать `publication_fixtures()` в `benchmarks/beam_response_epoch_fixture.py`, `tests/test_beam_publication_fixture.py`, `tests/test_beam_final_materialize_coverage.py`; новый physical probe `beam_response_publication_probe.py`.

**Интерфейсы:** `FinalTransaction` содержит private frontier, target coverage, pending history, sticky errors и completion generations. `prepare_final_publication(...)` начинает попытку; `commit_final_publication(current_state, transaction, completed_history, common_error)` возвращает опубликованное состояние только после всех завершений.

- [ ] RED: duplicate target across epochs, missing target, out-of-range target/source, late history decode failure, error in empty final epoch, error одного rank после успешных ответов остальных.
- [ ] Assert старый frontier и все history layers неизменны при любой ошибке; новый depth недоступен; повторная попытка не наследует частично добавленный слой.
- [ ] Расширить существующие fixtures независимыми parent/source/move данными. Routing-only arbitrary response bytes не использовать как valid target corpus.
- [ ] Соединить реальные materialize/response/coverage/cleanup/history operations; явным образом дождаться DMA и потребителей до commit.
- [ ] Нулевой common_error не является доказательством drain: dependency должна зависеть от результатов реальных stores/transfers.
- [ ] Проверить host atomic `append_all_rank_layer` после завершённого transport; затем physical 8-TPU transaction с fault injection.

**Приёмка:** один успешный depth публикует frontier/history согласованно на всех ranks; неуспешный — нигде.

## Задача 4. Первый исполняемый production depth caller

**Файлы:** новые `beam_runner.py`, `beam_depth_control.py`, `benchmarks/beam_depth_replay.py`, `tests/test_beam_depth_runner.py`; существующие stages подключаются через явные интерфейсы.

**Интерфейсы:** `DeviceBeamState` PyTree с frontier/counts, resident A/B и controls, histogram generations, threshold slots, S5 state, solved arena, scratch и sticky error/stop. `make_sharded_beam_depth(config, mesh, *, mode="fixed_scores", interpret=False)` создаёт callable `(state, score_keys, tables, replay_schedule) -> DepthAttempt`. `publish_depth` использует задачу 3.

- [ ] RED: один полный depth на малом deterministic fixture должен воспроизвести trace задачи 2.
- [ ] Соединить S2 → S3 → collector → S4 → S5 → final cap/balance → requests/responses → history. Host не извлекает candidate counts через `.item()` для внутренних решений.
- [ ] Проверить collector single-writer, S4 reservation, histogram commit-before-counter, общие S5 epochs, монотонный threshold и fail-closed publication.
- [ ] Разделить admission и drain: при sticky fatal новая обычная работа не назначается, уже начатая безопасно завершается. `pallas_claim_ready` сейчас сам fatal lane не проверяет; исправление должно учитывать осознанный drain mode.
- [ ] Получить complete one-depth local trace, затем actual 8-device serialized execution. Малый intermediate fixture с K1/K2=0 допускается для локализации, но не закрывает полную задачу.

**Приёмка:** существует единая вызываемая композиция и exact first-depth replay; отдельные функции/fixtures этим результатом не считаются.

## Задача 5. Масштабируемые sort/compact/dedup/histogram

**Файлы:** `beam_external_sort.py`, `beam_s4_histogram.py`, `beam_receive_batch.py`, при необходимости новые `beam_sort_merge.py`, `beam_scan.py`.

**Интерфейсы:** `pallas_sort_candidates(words, count, *, mode, scratch, tiles)`, `pallas_compact_candidates(...)`, `pallas_score_histogram_tiled(...)`. Полные comparator/validity/count/neutral-tail семантики совпадают с reference.

- [ ] Зафиксировать memory/traffic model tile-sort+merge и radix; выбрать реализацию по production geometry, не простым увеличением 16K cap.
- [ ] RED: >16384, минимум 32768 allocated records; cross-tile duplicates, high unsigned keys, parent64/route ties, non-power-of-two logical count и poisoned tails.
- [ ] RED histogram: total равен survivors; bins=307201 для соответствующего score profile, padded bins нулевые, count carries не теряются.
- [ ] Реализовать bounded VMEM + HBM ping-pong и hierarchy scan; сохранить старый small bitonic как diagnostic reference.
- [ ] Подключить к caller задачи 4 и подтвердить тот же trace до hardware performance сравнения.
- [ ] Проверить physical compile/execution на production capacities и фактическую память.

**Приёмка:** отсутствие диагностических 16K ограничений на заявленном profile, неизменные winners/гистограммы, bounded allocations.

## Задача 6. Production S2, K1/K2, solved и общий stop

**Файлы:** `beam_stream2.py`, `beam_stream2_k2.py`, `beam_solved_collect.py`; новый `beam_stop_control.py` лишь при необходимости.

**Интерфейс:** immediate hash, validity, found, solution hash и suffix id остаются раздельными; bounded solved append выдаёт attempted/stored/overflow и completion.

- [ ] RED: root solved, direct child goal, K1-only, K2-only, несколько suffix hits с победителем по исходному BFS order.
- [ ] RED: solved arena overflow, счётчик на границе, один поздний solved rank при остальных пустых.
- [ ] Ограничить live parents/tables tiles; заменить Python unroll всех suffixes ограниченным device loop/tiled lookup.
- [ ] Перенести solved records в bounded HBM append; общий stop проходит согласованные collective epochs.
- [ ] Восстановить полный путь prefix + K2 + K1 и применить к исходному puzzle; достижение central state обязательно.
- [ ] Подключить к full caller и включить во все окончательные multi-depth gates.

**Приёмка:** K1/K2 функциональны на production tables, ресурсные границы явны, solution replay и stop согласованы.

## Задача 7. Resident collector, bounded RDMA и S4/S5 commit

**Файлы:** `beam_collector.py`, `beam_remote_exchange.py`, `beam_receive_batch.py`, `beam_s4_ready.py`, `beam_s4_commit.py`, `beam_s5_epoch.py`, `beam_scratch.py` и runner.

**Интерфейсы:** `reserve -> write records -> commit count`; ring operations идентифицируются epoch+slot+generation; threshold/histogram readers используют опубликованную generation.

- [ ] RED: delayed send/recv/consumer, многократный slot wrap, zero-count asymmetric traffic, duplicate reservation, stale ACK, reader старой histogram/threshold generation.
- [ ] Заменить полные копии resident A/B записью только зарезервированного диапазона в aliased HBM; completion publication зависит от data stores.
- [ ] Заменить retained `epochs+2` snapshots ограниченным ring. Source жив до wait_send, destination жив до receive+consume+ACK.
- [ ] S4 имеет exclusive ownership; histogram активируется после записи; completed jobs увеличиваются после records+hist commit. S5 использует только committed generation.
- [ ] Все ranks участвуют в одном S5 service epoch даже без local work; ни одной односторонней ранней ветки вокруг collective.
- [ ] Сначала serialized correctness и physical multi-wrap exchange; затем controlled overlap при одинаковых данных.

**Приёмка:** residency подтверждена compiled alias/donation memory report; протокол подтверждён actual execution; host oracle отдельно.

## Задача 8. Реальные три scratch overlays и границы lifetime

**Файлы:** `beam_scratch.py`, `beam_depth_control.py`, runner; расширить `test_beam_scratch_layout.py` и `test_beam_scratch_access.py`.

**Интерфейс:** phase transition `streams -> final_select -> final_materialize` принимает generations фактически завершённых DMA/writers/readers, а не декоративный token.

- [ ] RED: phase switch с незавершённым consumer/send/history transfer, чтение старого поколения после donation, overlap несовместимых scratch views.
- [ ] Подключить arena к caller, сохранить persistent frontier/weights/tables/solved вне временных layouts.
- [ ] Подтвердить addresses/aliasing и peak allocation в compiled reports и runtime profile; read helper с копией HBM не считать zero-copy.
- [ ] Проверить late abort и повторную depth attempt без преждевременного reuse.

**Приёмка:** реальные allocations соответствуют трём взаимоисключающим layouts и не нарушают lifetime.

## Задача 9. Полное CUDA / 8-TPU fixed-score multi-depth сравнение

**Файлы:** trace/fixture/probe задачи 2 и 4; reference capture вне read-only CUDA checkout; машинные manifests и отчёт.

- [ ] Зафиксировать actual CUDA executable/source hashes/config, score table, topology и schedule.
- [ ] Выполнить depths 1, 2, 5, 10 для 120/24 и 150/30; uniform/uneven/all-to-one/empty ranks, duplicate-heavy/ties, K1/K2, overflow/stop, slot reuse и rollback.
- [ ] Сравнить full metadata/winners/threshold history/cap/balance, logical frontier, нулевые хвосты, history и solved paths. Сохранять first divergence.
- [ ] Выполнить отдельные capacity gates production HBM профиля; toy fixture не доказывает масштаб.
- [ ] Зафиксировать восемь реально исполняющих sharded devices и отсутствие обязательных skipped source checks.

**Приёмка:** все перечисленные cases exact согласно заранее принятому контракту; CPU C++ не заменяет CUDA evidence.

## Задача 10. Actual inference и score-key bridge

**Файлы:** новый `beam_score_keys.py`, adapter существующего inference и runner; тесты score arithmetic.

**Интерфейс:** `pallas_quantize_scores(q, valid, *, move_count, score_scale, score_max_q, interpret=False)` выдаёт uint32 score keys с явной validity и error policy.

- [ ] RED: FP32 clamp/scale/ties-to-even около half-way и границ, negative input, верхний clamp, NaN/Inf gate, padded move lanes.
- [ ] Сравнить score keys с CUDA scorer отдельно от BF16 равенства Artgor Q.
- [ ] Подключить inference за стабильным interface; при fusion устранить q_float HBM только после проверки неизменной arithmetic.
- [ ] Замерять Q/keys/beam divergence раздельно; сохранить checkpoint/model-source/input hashes.
- [ ] Выполнить actual-model multi-depth и solution replay после fixed-score acceptance.
- [ ] `exact_split` сохранить baseline/fallback; all-Pallas engine/default требуют своих ранее согласованных gates.

**Приёмка:** реальная модель подключена к той же принятой дискретной архитектуре, особенности численной арифметики явно задокументированы.

## Задача 11. Профиль, сравнение с Artgor и воспроизводимый итог

**Файлы:** отдельный accepted-workload benchmark, `docs/TPU_CURRENT_ACCEPTANCE.md`, финальный technical report; исторический ledger сохранить.

- [ ] A: inference-only original JAX / exact hybrid / выбранный engine на одинаковых batch/data; 3 warmup, 21 синхронизированный чередующийся sample, spread и CI.
- [ ] B: полный новый TPU beam / Artgor notebook при совпадающих puzzle/model/beam/depth/stop. Если алгоритмы различаются, явно сравнить работу/качество и границы применимости speedup.
- [ ] C: CUDA / 8-TPU per-stage и complete-depth profile с hardware/runtime/precision/allocated capacity.
- [ ] Сохранить S1–S5/final/history latency, states/children/survivors, sort passes/bytes, local/remote bytes с padding, HBM/VMEM, startup/steady/drain.
- [ ] Для overlap сопоставить compute-only/transfer-only/serialized/overlap с одинаковыми outputs и device trace. Async Python dispatch не является доказательством concurrent execution.
- [ ] Сохранить исходный six-corpus 16K/32K gate и 99% одностороннюю bootstrap-границу, если продвигается exact inference winner; не менять критерии после результатов.
- [ ] Scoped публикация accepted и rejected evidence с воспроизводимыми командами; проверить состав файлов, исключить секреты и несвязанные данные.
- [ ] В итоговой matrix для каждого требования указать implementation/interpreter/CPU-source/compile/8-device/integration/performance evidence с SHA и артефактами.
- [ ] Удалить мониторинг только после завершения всех обязательств полного objective.

## Порядок исполнения и проверок

1. Сейчас: Task 0 по terminal status; пока очередь занята — Task 1–3, reference/trace и skeleton реального caller.
2. Затем закрыть хотя бы один полный serialized depth (Task 4), чтобы новые primitives проверялись на реальном стыке.
3. Масштаб/lookup/residency/lifetimes (Tasks 5–8) должны вернуться в этот caller, а не оставаться отдельными demos.
4. CUDA/8TPU fixed-score gate → actual model → performance (Tasks 9–11).
5. Для каждой программной правки: необходимый named regression RED → минимальная реализация → targeted GREEN; полный обязательный project run на известном snapshot перед объявлением изменения проверенным. Зафиксировать skips и source oracle mode.
6. Не запускать конкурирующую полную suite. Если код изменился во время текущего run, его результат относится к реально загруженному snapshot и не покрывает автоматически финальный diff.
7. Каждая завершённая задача — scoped commit с тестами и evidence. Сначала закрывать контракт caller, затем оптимизировать его по профилю.

