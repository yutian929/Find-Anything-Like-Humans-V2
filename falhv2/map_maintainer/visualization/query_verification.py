"""Incremental reference coverage for an explicitly supplied decision policy.

Raw visual-model YES/NO is diagnostic. A backend must also return
``conclusive=True`` after its final evidence policy before it can accept/reject.
This coordinator never invents confidence thresholds or turns missing views into
negative evidence. It is unused unless a viewer receives a factory explicitly.
"""
from .query_worker import QueryVerificationWorker


class QueryVerification:
    def __init__(self, factory):
        self.worker = QueryVerificationWorker(factory)
        self._key = None
        self._history = {}
        self._selected = {}
        self._submit_error = None

    def clear(self, request_id=None):
        self._key = None
        self._history.clear()
        self._selected.clear()
        self._submit_error = None
        self.worker.clear(request_id)

    def evaluate(self, query, request_id, instances):
        key = query, request_id
        if key != self._key:
            self._key = key
            self._history.clear()
            self._selected.clear()
        pools, missing = {}, {}
        for item in instances:
            views = {}
            missing[item['id']] = 0
            entries = item.get('query_views', [])
            for entry in entries:
                token, quality, payload = ((entry['ref_token'], entry['quality'], entry['payload'])
                                           if isinstance(entry, dict) else entry)
                if payload is not None:
                    views[token] = (float(quality), payload)
                else:
                    missing[item['id']] += 1
            # A snapshot's features enumerate its current reference inventory.
            # Query image capture may omit an entry entirely, not only supply a
            # None payload. Neither omission nor a duplicate token can satisfy
            # the universal coverage required for a conclusive NO. Adapters
            # without a feature inventory must supply one query_views entry per
            # current reference, using None for missing imagery.
            expected = max(len(item.get('features', [])), len(entries))
            missing[item['id']] = max(missing[item['id']], expected - len(views))
            pools[item['id']] = views
        self._history = {gid: {token: row for token, row in self._history.get(gid, {}).items()
                               if token in views} for gid, views in pools.items()}
        self._selected = {gid: token for gid, token in self._selected.items()
                          if gid in pools and token in pools[gid]}
        previous = self.worker.poll()
        if (previous['query'], previous['request_key']) == key:
            for gid, row in previous['results'].items():
                if gid in pools and row['ref_token'] in pools[gid]:
                    self._history[gid][row['ref_token']] = row
        jobs, rows, pending = [], [], []
        for gid, views in pools.items():
            history = self._history[gid]
            trusted_yes = any(row.get('conclusive') is True and row['decision'] == 'yes'
                              for row in history.values())
            untested = [token for token in views if token not in history]
            if not trusted_yes and untested:
                token = self._selected.get(gid)
                if token not in untested:
                    token = max(untested, key=lambda t: views[t][0])
                self._selected[gid] = token
                jobs.append(dict(gid=gid, ref_token=token, payload=views[token][1]))
                pending.append(gid)
            rejected = bool(views) and not missing[gid] and len(history) == len(views) and all(
                row.get('conclusive') is True and row['decision'] == 'no' for row in history.values())
            decision = 'accepted' if trusted_yes else 'rejected' if rejected else 'uncertain'
            reason = ('核验策略接受' if trusted_yes else '所有可用参考均被核验策略拒绝' if rejected
                      else '等待剩余参考核验' if gid in pending else '缺少可核验图像' if not views
                      else '图像观测或最终判定依据不足')
            rows.append(dict(id=gid, decision=decision, reason=reason,
                             verified_references=len(history), available_references=len(views),
                             missing_references=missing[gid],
                             reference_results=list(history.values())))
        signature = (key, tuple((gid, tuple(views)) for gid, views in pools.items()))
        try:
            if self._submit_error and self._submit_error[0] == signature:
                raise RuntimeError(self._submit_error[1])
            generation = self.worker.submit(query, jobs, request_key=request_id)
            error = None
            self._submit_error = None
        except Exception as exc:
            generation = None
            if self._submit_error and self._submit_error[0] == signature:
                error = self._submit_error[1]
            else:
                error = f'{type(exc).__name__}: {exc}'
                try:
                    self.worker.clear(request_id)
                except RuntimeError:
                    # close() can race this error path; closed workers already
                    # discard every queued/result item and cannot publish.
                    if not self.worker.poll()['closed']:
                        raise
                self._submit_error = (signature, error)
            # A capacity/configuration error is an explicit unknown, never a
            # partially covered not-found. No busy retry loop is required.
            for row in rows:
                row.update(decision='uncertain', reason=error)
            pending = []
        accepted = [row['id'] for row in rows if row['decision'] == 'accepted']
        uncertain = [row['id'] for row in rows if row['decision'] == 'uncertain']
        status = ('accepted' if accepted else 'not_found'
                  if rows and not uncertain and not pending and error is None else 'uncertain')
        return dict(query=query, request_id=request_id, generation=generation, status=status,
                    accepted_ids=accepted, uncertain_ids=uncertain, pending_ids=pending,
                    complete=not pending, error=error, rows=rows,
                    reason='当前地图未检索到可信目标；不代表物理场景不存在' if status == 'not_found'
                    else '核验仍在进行' if pending else '请核对候选或补充观测',
                    scope='registered_instances_only', method='injected_verification_policy')

    def close(self):
        self.worker.close(timeout=.25)
