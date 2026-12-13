# Восстановленный боковой аудит TPUBeamSearch — 2026-09-26

Это исторический текст трёх полностью сохранившихся сообщений бокового чата `01a0df0d-f20d-7161-97bb-9cd1894a02f4`, доставленных основному чату `01a044b9-b9f6-7522-a366-58c7c9201185`. Текст восстановлен из его локального rollout, а не написан по памяти. XML entities декодированы для чтения; точные исходные строки и timestamps сохранены в [JSON-архиве](2026-09-26-side-audit-messages.json).

Сам боковой чат не найден через `read_thread` и в основной таблице локальных threads. Его полный внутренний журнал, неподтверждённые черновики и ответы экспертов этим восстановлением не удостоверены. Восстановлены все три найденных исходящих сообщения, включая 17 замечаний F1–F17 и план Task 0–11.

**Не применять исторические статусы как актуальные.** После этих сообщений основной агент исправил F1/F2/F15 и начал F16. Текущие решения и порядок действий — в [актуальном handoff](2026-09-26-side-audit-handoff.md) и [плане](../superpowers/plans/2026-09-26-tpu-beam-end-to-end-recovery.md). Номера строк ниже относятся к срезу исходного аудита.

---

## Сообщение 1: 2026-09-26T18:54:44.63Z, ordinal 69557

Иван попросил в боковом чате проверить твою работу/проект и передать советы. Провёл read-only аудит текущего diff и benchmark; файлов и процессов не менял. До Kaggle submission учти:

1. Подтверждённый пробел покрытия: benchmarks/beam_production_packing_execution.py:16–38 назначает пустые/error/exhausted случаи устройствам 2,3,4,5,7. Реальный payload gather выполняют только устройства 0,1,6; ненулевые передачи есть только peer 0..2. exact_by_device=True не подтверждает ненулевой packing на всех восьми TPU и всех peer. Добавь отдельный all-live раунд для каждого устройства/peer либо циклически переставь случаи в нескольких вызовах одного executable; negative cases сохрани отдельно. Не нужен новый kernel на каждый случай.

2. Подтверждённая слабость acceptance: строки124–135 используют np.array_equal и только записывают dtype/hash. np.array_equal не требует одинаковых dtype; текущие данные 0..524287 точно представимы float32, поэтому конверсия в float32 может получить exact=True при другом байтовом SHA. Явно проверяй shape и dtype uint32 обоих выходов и равенство SHA; включи в payload 0, 0xffffffff, 0x80000000, 0x7fffffff, 0x01000001 и псевдослучайные полные uint32. Нужен тест, что validator отвергает dtype mismatch/битовую порчу. Это дефект проверки, не доказанный дефект kernel.

3. Важное отличие от физически успешного probe: beam_final_chunk.py:70 передаёт staging[...] — сначала читает всю [planes,256] матрицу, затем helper режет value-array. У probe строки61–62 отдельные Ref loads staging[:,pl.ds(0,128)] и staging[:,pl.ds(128,128)]. Это разные IR/layout пути. Не утверждай, что production повторяет успешный путь 1в1. Лучше сохранить именно отдельные Ref loads и передать helper две половины либо проверить оба в одной изолированной compile bundle. Возможный compiler риск, не установленная причина будущей ошибки.

4. Старое ошибочное «прошло на восьми TPU» ты уже исправил правильно. Новый gate пока только локальная упаковка на восьми устройствах: в нём нет RDMA. После его успеха следующая полезная проверка — make_final_response_chunk_call / существующий full response fixture gate. Подготовь последовательный conditional bundle packing -> response composition -> 11 fixtures/33 epochs в одной TPU session, с отдельными subprocess logs/returncodes/partial JSON. Это сокращает месяцы очередей на одно мелкое действие, сохраняя локализацию abort.

5. run() допускает существующий output dir (строка87). При повторе после успешного запуска и compile abort старый compiled.hlo.txt может остаться. Используй уникальный каталог попытки/отказ от reuse, а не выводи успешную компиляцию из наличия файла. source_sha=git HEAD тоже не удостоверяет dirty source; Kaggle launcher должен проверять фактический checkout SHA и чистоту либо сохранять hashes исполняемых файлов.

6. По процессу: общий pytest запущен до добавления нового benchmark/test и его дальнейших edits. Зафиксируй, какие файлы/снимок он реально покрывает; не называй его full-suite проверкой финального diff без оговорки. Уже проходившие focused checks и это состояние можно учесть без бесконечных повторов. TPU_PORT_LEDGER начинается с устаревшего 'Collector V4 pending', хотя ниже уже есть terminal result: вынеси наверх компактную текущую таблицу critical path (gate / latest SHA / hardware evidence / next blocker), историю оставь ниже.

Приоритет: усилить новый физический gate и сохранить успешную форму Ref loads, затем запускать связанный response caller. Нового доказанного нарушения алгоритма beam в этом узком просмотре не найдено.

---

## Сообщение 2: 2026-09-26T19:22:57.304Z, ordinal 70236

Независимый read-only аудит TPUBeamSearch по явному запросу Ивана: провести глубокий аудит текущего проекта (не «Мухи»), составить подробный план и передать основному агенту. Файлы/процессы/Git/remote jobs я не менял; субагентов не использовал. Это review/handoff, не разрешение перезапускать текущий TPU job.

Срез: локальный main дошёл до 80c09bcdd355f774f2d8e4966627d3bf877f7583 во время аудита. Активный production-packing V1 привязан к e71c92261811961307d3f2c13d93f36ad45d6a06, launcher 1f0f0f5. Не отменять и не дублировать. Источник архитектуры D:/100XH100 только читал; ARCHITECTURE_NEED последняя правка 894095f2. Сам D:/100XH100 dirty (включая production_runner/runtime_config/static_memory/config.hpp), поэтому будущий CUDA baseline обязан фиксировать не только HEAD, но релевантный diff/хеши.

Корень P = C:/Users/Иван Литвак/Documents/ChatGPT/TPUBeamSearch. Все относительные ссылки ниже от P.

ВЕРДИКТ
Направление переноса соответствует замыслу: uint8 states, full Hash128 и parent64 в uint32 SoA, source/owner/move, resident A/B, no shard top-k/spill, coordinated S5 и точный final cap. Есть много полезных и честно размеченных локальных/TPU gates. Но это ещё набор примитивов и частичных композиций, НЕ законченная реализация multi-GPU архитектуры на TPU. В src нет полного production depth-loop, который обеспечивает обязательства callers. Нельзя выводить готовность beam или его ускорение из packing/response/inference gates.

АУДИТ: конкретные дефекты и ограничения

F1 [P1, воспроизведён, проверочный oracle] beam_dma_ring.py:28,40-49,51-63,101-103.
_epochs хранит ссылки на изменяемый объект _Slot. При reuse старое epoch_complete меняется вслед за новой эпохой.
Воспроизведение: publish_ready(0,0); start(0,0,count=0) => epoch_complete(0)=True; publish_ready(2,0) => epoch_complete(0)=False; завершение epoch2 снова делает epoch0 True. Второй start той же nonzero эпохи также принимается без ошибки.
Это НЕ доказательство ошибки physical RDMA, но дырявый oracle может одобрять неверный протокол. Исправление: явная семантика retired epochs, immutable completed-epoch state либо bounded retirement watermark, раздельные source/destination lifetimes, запрет duplicate start/reused epoch. Tests: old completion stable after wraps; duplicate start; stale wait/ack; both zero/nonzero; multiple independent slots. Не плодить безграничный production history ради теста.

F2 [P2, воспроизведён, validation] beam_history.py:128-156.
reconstruct_history проверяет source rank только при remaining>1. HistoryEntry(0,9<<16), depth=1, world_size=8, move_count=24 возвращает нормальный path вместо отказа. Аналогично последний/root entry многослойного пути обходится без rank validation. Декодер history SoA rank проверяет, но solved entry может войти напрямую. Проверять route/source каждой записи независимо от необходимости предыдущего lookup; отдельно валидировать root parent и replay всего пути в puzzle oracle. Это malformed-input gap, не свидетельство испорченных валидных текущих решений. Тест должен оставить правило «при depth1 не читать предыдущую history».

F3 [P1, отсутствующий integration contract] Общий depth runner.
Поиск plan_scratch/append_all_rank_layer/pallas_claim_ready/pallas_run_reserved_s4 показывает почти исключительно определения, tests и отдельные probes. artgor_staged_beam.py — другой, ранее существующий Artgor beam, не новый multi-GPU-style pipeline. Нет одного executable caller, отвечающего за collector ownership, резервирование S4, committed histogram generation, S5 counters/epochs, stop, три scratch фазы и atomic frontier/history publication.
Ссылка: docs/TPU_PORT_LEDGER.md:173-186 прямо отмечает whole depth not implemented. Не объявлять «архитектуру сделали» после каждого отдельного kernel.

F4 [P1, safety-critical integration gap] Stop/error/publication.
beam_s5_epoch.py:13-20 требует внешнего drain S4 writers/threshold readers и freeze hist; complete_call прямо НЕ cross-rank barrier.
beam_final_agreement.py возвращает coverage/error, НЕ publication и НЕ доказательство drain.
beam_history.py:96 атомарен только на host; внешний caller должен закончить transfers и common decision.
beam_scratch.py:26 лишь расчёт layout; write helper требует donation/exclusive lifetime, read helper копирует HBM, не zero-copy.
beam_s4_ready.py:46 не учитывает sticky fatal control[7,0]; при готовом буфере он может назначить работу после fatal. Можно сознательно поддерживать отдельный drain mode, но обычное назначение после fatal должно блокироваться runner-ом либо самим API, не надеждой на будущего caller. Это не обвинение готового runner: такого runner ещё нет.
Нужен один fail-closed state machine: abort не публикует ни один rank/depth, все ranks проходят согласованный collective tail, старый frontier/history сохраняется, scratch не переиспользуется до drain. Ошибки поздних/пустых epochs не теряются.

F5 [P1, функциональная неполнота] Финальный response routing gate ≠ финальный commit.
docs/research/2026-09-16-response-publication-gate.md подтверждает: текущие 11 fixtures/33 epochs имеют произвольные bytes120..123, не валидные destination-local target indices.
Даже exact этого gate докажет только routing/source order. Отдельные publication_fixtures() в benchmarks/beam_response_epoch_fixture.py и tests/test_beam_publication_fixture.py уже добавляют корректные target indices/poison padding и локальные coverage faults; tests/test_beam_final_materialize_coverage.py проверяет локальную композицию. Их НЕ надо писать заново. Но physical beam_response_epoch_probe.py всё ещё использует routing-only corpus; publication_fixtures прямо не генерирует history. Следующая композиция обязана использовать уникальные target indices на весь depth across senders/epochs, независимые source/parent/move для history, poison padding; errors duplicate-across-epochs/missing/out-of-range/late failure. Сохранять private frontier до общей coverage+history decision, затем единственный commit. Нужен fault после последнего непустого и после пустого epoch.

F6 [P1, масштабируемость] S3/S4 остаются небольшими sorting baselines.
beam_external_sort.py:122-141 — один HBM compare/exchange dispatch на каждый шаг bitonic; _pallas_external_dedup:171 ограничен N<=16384. Два sort при N=16384 =210 full-array passes. Теоретический минимальный read+write только 11 uint32 planes двух sort =288.75 MiB; дополнительные partner reads и другие стадии не включены. Это аналитический traffic, НЕ измеренная bandwidth/latency.
beam_receive_batch.py:28-30 также N<=16384; beam_remote_exchange.py:140-153 integrated S3/collector вообще ABI128.
Просто увеличить cap недостаточно: нужны bounded HBM scan/compaction + tile-sort/merge либо radix с полным unsigned lexicographic comparator; никакого local/shard top-k и отсечения ради скорости.

F7 [P1, residency/performance contract] Collector функционально копирует resident buffers.
beam_collector.py:44-108 append<=128 проходит все capacity/128 тайлы ОБОИХ A/B и создаёт новые outputs. Group append:111-158 повторяет это на каждую входную пачку128. Control commit — отдельный pallas_call без data dependency на record outputs; безопасность сейчас только при ожидании ВСЕГО tuple, как и написано.
pallas_collector_scatter:277-339 также не доказательство concurrent in-place publication.
Нельзя подключать только returned control к следующей асинхронной стадии и считать записи видимыми. Следующий production вариант: preflight whole group, запись только занятого диапазона в aliased HBM, explicit stores-complete→count publish dependency, device ownership, compiled memory/donation report. Сначала serialized correctness, затем overlap.

F8 [P1, ограниченный транспорт] Snapshot exchange не resident streaming ring.
beam_remote_exchange.py:3,87-104 сохраняет epochs+2 snapshots; nonzero peer передаёт full capacity, не count. beam_receive_batch.py потом снова сортирует snapshots и компактифицирует. Это полезный диагностический baseline, но не bounded slot→collector transport с освобождением после consumer ACK. make_final_chunk_exchange также retained snapshots, capacity128 на peer.
Следующий вариант должен явно разделять wait_send (source reuse), recv completion, collector consume и ACK (destination reuse), сохранять semaphore поколения, zero-count participation и общий stop. Только профиль четырёх режимов (compute-only/transfer-only/serialized/overlap) доказывает overlap.

F9 [P1, S2/K1/K2 production не готов] beam_stream2.py:77-78 кладёт полные parents/generators/Zobrist в BlockSpec для КАЖДОГО candidate tile; full parents flatten+dynamic gathers. Это реальный масштабный VMEM/reload риск, не доказанный exact source cause исторического Mosaic abort. Переписать как bounded parent tiles/immutable-table accesses с той же hash/move/padding semantics, проверить production sizes на железе.
beam_stream2_k2.py:30 — Python unroll по ВСЕМ suffixes, каждый добавляет compose+hash+merge dispatches. Автор честно называет diagnostic. При больших K2 compile/code-size explode; нужен ограниченный device loop/tiled lookup, ранний first hit по исходному BFS порядку, immediate hash отдельно от solution hash.
beam_solved_collect.py:7-16 — full VMEM small-capacity diagnostic; candidate loop со сканированием/выборками input и широкими writes. Нужен bounded HBM collector, attempted/stored/overflow, доказанный no counter wrap, общий stop. Не отключать K1/K2 ради прохождения end-to-end.

F10 [P1, histogram scaling + ownership] beam_s4_histogram.py:19-53 ограничен16K, строит восьмикратные score planes, сортирует и читает весь (8,N) sorted block для каждого128-bin tile. При SCORE_SCALE1024/MAX300 bins307201 — 2401 выходных tiles. Это не масштабируемая production histogram. Требуется tiled/sparse-or-dense exact histogram с carry-aware counts и явной generation; A/B active pointer только после записи histogram. pallas_sum_committed_histograms имеет дополнительную ABI границу по shard count. Capacity/shards/bins должны проходить единый validated config, не независимо принятую геометрию разных функций.

F11 [P1, S1→beam gap] quantize_score находится только в stream1_reference.py:24 и test_stream1_contract. stream1_pallas_inference возвращает BF16 Q; нового production Pallas uint32 score-key producer и полного S1/S2 join не найдено.
Контракт архитектуры: FP32 clamp/scale/ties-to-even, finite policy, MOVE_COUNT logical vs padded outputs, invalid mask/sentinel, goals bypass threshold. Это отдельный обязательный integration gate. Сначала фиксированные scores, затем реальные Q/модель; смешивание сейчас затруднит локализацию ошибок. Не менять BN/default exact_split.

F12 [P1, критерий «GPU==TPU» пока недостаточно формализован]
Одинаковые scores НЕ гарантируют одинаковые traces при другом распределении batches/порядке arrivals/periodic threshold epochs. Нужно зафиксировать schedule и ordering для первого строгого replay. Проверять не только состояния, но Hash128/full parent64/route/dedup winners/threshold history/ties/global cap/balance/request-response/history и recovered path.
После этого независимо расписанные исполнения допустимо сравнивать по явно принятому эквивалентностному контракту, не задним числом называя любую divergence «TPU optimization». Сначала first divergence с trace, затем объяснение. Не заменять основной алгоритм глобальным новым top-k.
Эксперту multigpu_beam отправлен именно вопрос о schedule-dependent parity; ask_experts вернул timeout. read_chat подтверждает сообщение3207 в архиве, ответа на момент проверки нет. Не выдаю догадки за совет эксперта.

F13 [P2, reproducibility/source oracle]
tests/build_beam_source_oracle.cmd компилирует из текущего D:/100XH100, не pinned export. tests/test_beam_source_parity.py, test_beam_external_stream3.py, test_beam_external_s4.py, test_beam_k1_keys.py и route test пропускаются без BEAM_SOURCE_ORACLE/BEAM_ROUTE_ORACLE. Green full pytest без этих checks не равен source parity. Binary может устареть независимо от репозитория.
Нужен manifest исходных файлов/defines/compiler/executable hashes, fail-fast required-oracle CI mode; exported CPU oracle != CUDA. Первый CUDA replay привязать к конкретным исходникам и launch geometry. Зависимости pyproject широкие jax>=0.10, runtime gates pin0.10.2/libtpu0.0.42.1: добавить tested constraints/profile, не смешивать runtime artifacts.

F14 [P2, документация/процесс]
Ledger — большой append-only журнал; в начале всё ещё «Physical V4 pending» и «S5 epochs not implemented», позже есть успешные проверки/реализация. Это создаёт повторные эксперименты и ложное ощущение общего процента готовности. Нужна короткая CURRENT acceptance matrix (implementation / interpreter / CPU-source / physical compile / 8-device execution / integration / performance, source SHA для каждого), историю сохранить.
Не отождествлять численность тестов с покрытием стыков. Полную suite запускать на замороженном snapshot ПОСЛЕ последней Python-правки; provenance/skip manifest обязателен.
Не превращать каждый failed TPU compile в отдельную очередь: сохранять минимальный failing expression в dependency-gated bundle, native abort в subprocess с partial JSON/log/HLO, независимые случаи продолжать, зависимые skip-with-reason.

F15 [P2, acceptance weakness в СЛЕДУЮЩЕМ gate] benchmarks/beam_response_epoch_probe.py:76-81 определяет exact только через count_nonzero(a[r]!=e[r]); output_sha256 записывает, но не сравнивает с expected. Нет явного exact shape/dtype gate. В отличие от обновлённого production packing validator, response gate может принять численно равный float/wider dtype вместо byte/control ABI. Добавить общий strict validator с shapes, uint8 wire/uint32 control, raw-byte hashes, per-rank equality и negative tests. Это не утверждение, что текущий kernel реально выдаёт неверный dtype.

ЧТО УЖЕ ИСПРАВЛЕНО / НЕ ЯВЛЯЕТСЯ ОШИБКОЙ
- Твой свежий production gate исправил мои прежние замечания: full-range uint32+sentinels, обязательные shape/dtype/hash, all_live на8devices×8peers, exist_ok=False, clean pinned checkout. _split_take теперь получает отдельные128 Ref-load halves. Не открывать эти пункты повторно.
- Старый split-gather V2 был unsharded peer-grid, не8-core execution; docs теперь честно исправлены.
- 35 planes — layout stress; фактический response payload32. Новый отчёт это уже разделяет.
- S4 clean-only near-capacity НЕ defect: точно соответствует D:/100XH100/cuda/stream3.cu:864-866. Старое упрощённое описание не должно откатывать правильный ready selector.
- README честно говорит exact inference fast path = Pallas embedding/head + неизменный JAX residual body,1.58–1.63× для этого участка. Это НЕ полный all-Pallas engine и НЕ1.6× весь beam.
- Atomic host history staging, full-width uint32/parent64, no shard top-k, source winner ordering, source-pinned launchers — правильные решения, сохранять.

В аудите использован static call-site/code/test review и два маленьких Python repro (без записи файлов), не запущена конкурирующая полная suite/TPU/CUDA. Это не доказательство отсутствия всех остальных багов. Ниже отдельным сообщением передам последовательный implementation/acceptance plan.

---

## Сообщение 3: 2026-09-26T19:25:32.769Z, ordinal 70291

Продолжение аудита: два дополнительных важных стыка и подробный implementation plan. Не дублировать существующие fixtures/modules; ниже новые имена — предлагаемые interfaces, а не утверждение, что файлы уже есть.

F16 [P1, конкретный ABI gap]
BeamStorage(150,30,...) в beam_types.py:36 даёт persistent STATE_STORAGE_LEN=160, что подтверждается test_beam_types.py. Но pallas_materialize_final в beam_final_materialize.py:19 требует parents.shape[1]%128==0; response caller также требует wire_width%128==0; scatter требует frontier.width==wire.width. Tests response roundtrip для state_len150 используют width256, не persistent160. Я не нашёл compact160→kernel256→compact160 adapter.
То есть логические/storage/tile widths правильно объявлены разными, но ещё не состыкованы. Нельзя считать beam150/30 поддержанным по одному host layout test или MLP inference. Нужен явный layout bridge с zero padding, response index offset150, memory/traffic accounting; либо отдельное обоснованное изменение persistent ABI (не молча160→256). Физические gates для120/24 и150/30 отдельно.

F17 [P1, production performance blocker]
beam_final_materialize.py:44-51 использует equality/reduction matrix ширины W×W для каждого permutation, один parent DMA и один response DMA на каждую request. Это честный диагностический workaround отказавшего gather, но quadratic vector work и мелкие DMA нельзя переносить в production throughput без замера. Сначала composition correctness; затем tile/group requests, работа с parent locality и легальным gathered/permuted layout без изменения source parent/move/target semantics. Сравнивать на тех же requests, не на synthetic contiguous-only.


# TPU beam end-to-end parity and production readiness — Implementation Plan

For agentic workers: выполнять inline без субагентов; task-by-task TDD/verification. Этот текст передан как план по запросу Ивана; сохрани его и аудит в docs/superpowers/plans/2026-09-26-tpu-beam-end-to-end-audit.md и отдельный audit doc, когда это вписывается в текущий scoped work. Я в side conversation файлов не создавал.

Goal: исполняемый Pallas TPU beam, семантически соответствующий зафиксированному MultiGPUBeamSearch, с воспроизводимым CUDA/8-TPU multi-depth replay, реальной моделью и отдельным профильным сравнением с Artgor.

Architecture: сначала bounded serialized production composition с device control и fail-closed publication. Затем заменить только доказанные correctness baselines масштабируемыми resident/pipelined kernels при неизменных логических контрактах. JAX — compilation/sharding/control shell; search arithmetic/transport data plane — Pallas.
Tech: Python/JAX/Pallas, pinned tested TPU runtime; NumPy/CPU C++ только подготовка/оракулы; CUDA reference read-only.
Spec: docs/TPU_ARCHITECTURE.md; актуальные superseding sections D:/100XH100/ARCHITECTURE_NEED.md + закреплённый CUDA source manifest.

Global constraints
- Одна TPU session; текущий QUEUED/RUNNING не отменять. Published source-first, потом pinned private launcher.
- Не менять BN/default exact_split, Karing, чужие артефакты; не писать в D:/100XH100.
- uint8 logical states; uint32 SoA сохраняет Hash128, parent64, score32, route32; runtime identities никогда через float.
- No spill, no shard/local top-k; overflow = coordinated fatal, не silent truncation.
- Goal bypass pruning; K1/K2 и original BFS suffix ordering обязательны для финальной готовности.
- Профили storage/state lengths120/24 и150/30; capacity/shards/MOVE_COUNT не зашивать из fixtures.
- CPU/JAXPR != TPU; compile != execution; device inventory != actual8-way sharding; fixed score replay != actual inference; inference speedup != beam speedup.

Review focus
1) Late/zero-count rank error после нескольких успешных epochs: ни один frontier/history не опубликован.
2) Slot reuse / stale generation / delayed receiver: neither phantom semaphore wait nor premature ACK/reuse.
3) Width150→storage160→kernel256; poisoned padding и high parent/hash words сохраняют смысл.
4) Cross-batch/rank/A-B duplicates, equal-score ties, cap меньше числа ties, empty ranks: source ordering, cap и history не теряются.
5) Counters у32/64 boundary, oversized group, VMEM/HBM bounds: fail before data publication, общий завершённый collective tail.

Для КАЖДОГО task: сначала named failing tests; сохранить RED; минимальная реализация; targeted GREEN; frozen full suite + обязательные source oracles (не silent skip); diff/check; scoped commit. После изменения Python во время suite старый result не покрывает новый tree.

Task 0 — Довести текущие gates, укрепить acceptance и oracle, не расширяя текущий remote job
Files modify: beam_dma_ring.py, beam_history.py, benchmarks/beam_response_epoch_probe.py, tests/test_beam_dma_ring.py, tests/test_beam_history.py; new benchmarks/beam_validation.py + tests/test_beam_validation.py при отсутствии общего strict helper.
Interfaces: validate_exact_arrays(actual, expected) -> JSON-safe result с exact/shape_ok/dtype_ok/byte_hash_ok/per_rank; не приводить actual к expected dtype перед сравнением.
RED:
- test_old_epoch_completion_survives_slot_reuse
- test_duplicate_start_and_stale_epoch_rejected
- test_root_source_rank_validated_without_history_lookup
- test_response_gate_rejects_equal_values_wrong_dtype
- test_response_gate_rejects_wrong_shape_and_high_bit_corruption.
GREEN: python -m pytest tests/test_beam_dma_ring.py tests/test_beam_history.py tests/test_beam_production_packing_execution.py tests/test_beam_validation.py -q.
Remote: terminal packing32 primary,35 stress отдельно; complete не all_exact. Скачать всё, source/runtime/device/shape/hash. После primary32 exact — существующий11fixtures/33epochs response gate, strict validator на НОВОМ pinned source если harness изменён (не приписать новому validator старый SHA). Current source без него остаётся historical scope. Не дублировать уже exact primitive runs.

Task 1 — Единый geometry/lifetime contract и wire/storage bridge
Files reuse beam_types.py/beam_scratch.py; create beam_runtime_contract.py, beam_state_layout.py; tests/test_beam_runtime_contract.py, test_beam_state_layout.py.
Interfaces:
BeamRuntimeConfig(storage: BeamStorage, logical_shards:int, resident_capacity:int, stream_batch:int, exchange_capacity:int, score_scale:int, score_max_q:float, k1_radius:int, k2_radius:int, solved_capacity:int);
validate_runtime_config(config) -> validated static geometry including physical_shards, bins, candidate_tile, wire/kernel width, max byte allocations;
pallas_expand_state_rows(compact, *, state_len, tile_width, interpret=False);
pallas_compact_state_rows(tiled, *, state_len, storage_width, interpret=False).
A runtime config must reject incompatible bounds of every selected implementation BEFORE allocation/JIT, not let one module accept256 shards and snapshot only128 physical.
RED:120/128 and150/160/256 roundtrip, all padding zero, target index exactly atSTATE_LEN, inactive move lanes excluded, capacity/shard/counter overflow, actual input validation not type annotations alone.
Pass: same logical bytes/hash/goal after roundtrip, physical memory plan accounts conversion/padding; no silent larger persistent representation.
Compiled memory report later confirms allocation, not this host validator.

Task 2 — Зафиксировать reference semantics, trace schema и CUDA provenance
Files: tests/build_beam_source_oracle.cmd, tests/beam_source_oracle.cpp; create benchmarks/beam_replay_fixture.py, benchmarks/beam_trace_schema.py, tests/test_beam_replay_fixture.py; docs/research/...parity-contract.md.
Record original source files/defines/compiler/exe hashes; mandatory-oracle mode fails missing/stale oracle. Не менять исходный CUDA checkout. Если нужен modified/instrumented CUDA runner — отдельный scoped copy/export, не D:/100XH100.
Trace schema per depth/rank/stage: input count/IDs, threshold epoch/value, full metadata8planes, ownership/shard, survivor clean/dirty, hist gen, final L/E/K prefixes, target ranks/indices, source parents/moves, frontier/history hashes, error/stop.
First strict comparison shares score table, batch order, rank topology, S4/threshold schedule. File/event trace differences stop at first stage divergence. Для асинхронного варианта заранее перечислить допустимую equivalent-order relation; unexplained divergence = reject.
RED fixture: zero hash/parent, high bits, equal scores, duplicates in different incoming batches and A/B, empty ranks, exact/over capacity, arbitrary MOVE_COUNT, deterministic solution path. Golden outcomes должны исходить из независимого oracle, не из production helpers.
Pass: CPU source parity reproducible; mark as CPU-only. CUDA capture remains separate later gate.

Task 3 — Реальная final transaction, прежде чем считать33epochs готовым final
Reuse publication_fixtures() и local coverage/materialize/history tests; extend original fixtures to retain independent history/source-parent-move.
Files: beam_final_agreement.py, beam_history.py + new beam_final_publication.py; benchmarks/beam_response_publication_probe.py; tests/test_beam_final_publication.py.
Interfaces:
FinalTransaction = private_next_frontier + target-coverage state + pending history records + sticky errors + completion generations.
prepare_final_publication(...) -> transaction; commit_final_publication(current_state,transaction,completed_history,common_error) -> state/committed flag.
Transaction не становится доступным следующему depth до transport/materialize/coverage/history completion. Error возвращает старый state/depth; staging можно затереть только после drain. Host history append_all_rank_layer остаётся single-writer после complete transfers.
RED:duplicate across epochs; late history decode failure; empty last-epoch error; invalid source/target; failure after valid earlier rank; retry keeps no partial layer; padding zero.
Pass: сначала local simulation, затем8-TPU physical compose actual responses + coverage/error + host completed history; no resource-lifetime claim from boolean common_error alone.

Task 4 — Один bounded serialized depth runner на одинаковых scores
Create beam_runner.py, beam_depth_control.py; tests/test_beam_depth_runner.py; benchmarks/beam_depth_replay.py.
Interfaces:
DeviceBeamState PyTree: current frontier/counts, resident SoA A/B+controls, hist A/B+active generations, threshold A/B+active, S5 state, solved arena/control, scratch arena, sticky stop/error, depth generation.
make_sharded_beam_depth(config,mesh,*,mode="fixed_scores",interpret=False) -> callable(state,score_keys,tables,replay_schedule) -> DepthAttempt.
publish_depth(state,attempt,completed_history) uses Task3 transaction.
Connect real S2 hashes/goals, S3, collector, ready claim/S4, S5, full final cap/balance/requests/materialize/responses/history; device scheduling, not host .item() on candidate counts.
First narrow tests may use K1/K2=0 to localize stages; clearly mark intermediate scope, not final support.
RED one-depth stage trace vs Task2; safe fatal after overflow; all ranks same collective sequence; threshold never increases; next frontier not visible until success.
Pass: meaningful multi-stage composition on128/256 candidates, then8-core serialized replay. No optimized speed claim.

Task 5 — Масштабируемые S3/S4 и histogram без изменения winners
Modify beam_external_sort.py or add beam_sort_merge.py + beam_scan.py; beam_s4_histogram.py, beam_s4_commit.py. Keep existing bitonic path as tiny correctness oracle.
Interfaces: pallas_sort_candidates(words,count,*,mode,scratch,tiles); pallas_compact_candidates(...); pallas_score_histogram_tiled(...); outputs preserve exact source comparator/count/neutral tail.
Choose tile-sort+merge or radix after memory/work model; for each pass fixed HBM ping-pong refs, bounded VMEM, hierarchical scan, cross-tile dedup; NOT naive global N log²N bitonic at production capacity.
RED capacity32768 and profile scale above16K; duplicate spanning many tiles; ties parent_hi/lo/route; unsigned max keys; non-power-of-two logical tail; histogram total==valid survivors, bins307201 and padded zero bins; no per-shard cap.
Pass CPU/interpreter differential; real TPU compile+execution at target capacities; compiled memory fits; inspect actual passes/bytes before performance conclusion.

Task 6 — Production S2, K1/K2 и solved/stop
Modify beam_stream2.py, beam_stream2_k2.py, beam_solved_collect.py; add beam_stop_control.py if needed.
Interfaces preserve current return semantics: immediate hash, valid, found, solution hash, suffix ID. Prepacked tables immutable dynamic arguments.
Tile parent reads, bounded suffix loop with first-hit BFS order; bounded solved HBM append with attempted/stored/overflow state. Global stop control has common epoch; no unilateral return around DMA/collectives.
RED root solved, immediate solved, K1-only/K2-only, multiple possible suffixes choose original first, disabled-zero-radius only when explicitly configured, arena full/overflow/wrap rejection, late solution on one rank while others empty.
Pass actual reconstructed path applied to original puzzle reaches central, not merely hash/fingerprint hit. Deliberate lookup collision fixtures must not be called a solve without source-equivalent validation/replay.
No full loop claim until this replaces the diagnostic static unroll/VMEM arena.

Task 7 — Resident collector/ring, S4/S5 ownership и реальные scratch overlays
Modify beam_collector.py, beam_remote_exchange.py, beam_receive_batch.py, beam_s4_ready.py, beam_s5_epoch.py/state, beam_scratch.py and runner.
Interfaces: reserve→store→commit_count with completion generation; ring_send/receive/consume_ack keyed by epoch+slot; phase transition streams→final_select→final_materialize requires drains, not flag alone.
Avoid full A/B copy per128 group and all-epoch retained snapshots. Store incoming range in donated/aliased arena; consume peer tile into collector then ACK; immutable source until send completion.
S4 exclusive per logical shard; committed histogram version captured by S5; increment completed-job count only after record+hist commit; all ranks request/reduce in same epoch even zero work; reader generation protections.
RED concurrent lifecycle simulator schedules, delayed send/recv, same-slot wraps, zero-count asymmetric traffic, stop mid-epoch, reader on old threshold/hist version, double reserve, phase change with outstanding consumer.
Pass interpreter/race detection where supported, compiled alias/donation memory report, physical multi-wrap exchange exact; profile still separately.
Не создавать fake fencing token, не зависящий от actual stores/DMA.

Task 8 — CUDA /8TPU full fixed-score multi-depth acceptance
Extend benchmark Task4: freeze source/config/fixtures, export actual CUDA reference traces from dedicated read-only source snapshot. CPU C++ result alone insufficient.
Run depths1,2,5,10 (small deterministic puzzles/fixtures), both120/24 and150/30 profiles; uniform/uneven/all-to-one/empty ranks; duplicate-heavy/ties; K1/K2; overflow/stop; slot wrap and publication rollback.
Compare traces to first divergence; final cardinality, bytes and ordering per approved contract, all IDs, history path, padding, counters, common stop. No source cause inferred only from compiler stack.
Pass every required case on8distinct sharded devices, retained machine-readable manifests; no skipped source oracle. Separate tests for production-sized HBM capacity, not only toy shapes.

Task 9 — S1 integration: сначала exact scores, затем реальная модель
Add beam_score_keys.py; compose existing validated inference behind explicit backend adapter without changing defaults.
pallas_quantize_scores(q,valid,*,move_count,score_scale,score_max_q,interpret=False) -> uint32 keys+valid; if possible fuse producer to avoid HBM q_float, but keep exact documented arithmetic.
RED ties-to-even near clipping, negative/upper bound, NaN/Inf rejected by gate, padded actions, logical state widths, goal bypass; compare scores with CUDA scorer's arithmetic contract separately from Artgor BF16 exactness.
Actual inference run uses identical checkpoint/model-source/input hashes across JAX/hybrid/all-Pallas candidates; report both Q equality and discrete beam divergence. Если модели/arithmetic разных backend дают разные score keys, не объявлять this fixed-score beam bug or exact-equivalent model silently.
Keep exact_split baseline; all-Pallas engine independently gated. Actual model multi-depth + solution replay after fixed-score gate.

Task 10 — Скорость и overlap, только на accepted workload
Files new benchmark/report; reuse frozen timing helpers with strict output validator.
Three comparisons:
A) inference-only vs original JAX / exact hybrid on same batch, warmup3,21 synchronized interleaved samples, spread/CI;
B) full new TPU beam vs original Artgor notebook with same puzzle/model/beam/depth/stop semantics (if algorithms differ report differences and quality/work, not misleading drop-in speedup);
C) GPU vs8TPU stage/end-to-end profile with hardware/runtime/allocated capacity/work counts explicit.
Measure S1..S5/final/history, states/children/survivors, sort traffic, local/remote bytes incl padding, peak physical HBM/VMEM, compile/startup/steady/drain.
For overlap compare same-work compute-only, transfer-only, serialized and overlapped; use device trace to establish actual concurrent DMA/compute. Host async dispatch is not proof.
If model gate is exact-promotion against hybrid retain original six corpora16K then32K and99% one-sided bootstrap rule; do not substitute21 repeats for required correctness.
Pass performance win only if full relevant outputs/quality unchanged and confidence supports it; else publish negative result and keep fallback/default.

Task 11 — Итоговый handoff/reproducibility
CURRENT_ACCEPTANCE matrix links exact source/run/device/oracle and outstanding gates; historical ledger preserved.
Publish audit fixes + accepted/rejected traces, profiler evidence, reproducible commands, runtime constraints, legitimate input/fixture restoration and hashes. Не заливать tokens/credentials/несвязанные данные.
Final report distinctly states implemented, physically accepted, measured, still unproven. Only after full agreed outcome remove existing automation; never because one isolated gate COMPLETE.

PRIORITY
Immediate: current packing→response terminal validation, F1/F2/F15 fixes, geometry bridge and full final publication. While TPU busy: build Task2 oracle/trace fixtures + Task4 serialized caller + lifecycle tests.
Then eliminate hard16K/128 and static K2 bottlenecks, connect ring/memory/S5, run true multi-depth. Actual inference after discrete logic, full-beam performance last.
Ключевая рекомендация процессу: переключить единицу прогресса с «ещё один primitive test» на «один закрытый invariant в реальной композиции», сохранив узкие compiler repro как вспомогательные, а не конечный результат.

