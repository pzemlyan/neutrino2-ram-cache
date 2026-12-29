# Авторство / Attribution

**Идея, постановка задачи, ключевые архитектурные решения и допуск к
продакшену — Peter Zemlyanukha (`pzemlyan`).**

**Всё остальное в этом репозитории сделано агентом и ИИ:**

| Часть | Кто выполнил |
|---|---|
| Идея патча, целеполагание, решение о деплое на прод | Человек — Peter Zemlyanukha |
| Реализация `batch_prefix_cache.py`, `real_views_codec.py`, `eviction_policies.py`, `n2rmkv1.py`, `prefix_snap_codec.py`, `prefix_snap_sections.py` | AI-агент OpenCode (модель Glimmer / Hy4.1), с делегированием части локальных аналитических и программных задач субагенту Neutrino-2 |
| Патч `server_prefix_cache.diff`, `scripts/install.sh`, `deploy/docker-compose.snippet.yml` | AI-агент OpenCode |
| Оффлайн-тесты, лицензионный анализ, документация, подготовка и публикация репозиториев Gitea / GitHub | AI-агент OpenCode |
| Ручное написание кода / документации человеком | Не выполнялось |

Формулировка для цитирования:

> Idea and supervision: Peter Zemlyanukha. Implementation, tests, documentation,
> licensing analysis and repository preparation: AI agent (OpenCode, Glimmer;
> with Neutrino-2 subagent delegation).

Это не отменяет авторских прав и лицензий upstream: код Fermion Research /
Neutrino-2 не входит в репозиторий и регулируется Apache-2.0 и Fermion
Community License 1.1 (см. `NOTICE`, `docs/LICENSE_NOTES.md`).
