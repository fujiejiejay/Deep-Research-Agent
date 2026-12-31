/* Research settings, human plan approval and the actual durable task tree. */
(() => {
  const depthNames = {quick:'快速',standard:'标准',deep:'深入',custom:'自定义'};
  const modeNames = {auto:'自动',quick:'快速',standard:'标准',deep:'深度'};
  const sourceNames = {web:'联网',kb:'知识库',hybrid:'联邦混合'};
  const taskNames = {pending:'待执行',blocked:'等待依赖',running:'执行中',verified:'已核验',gaps:'仍有缺口',
    failed:'执行失败',stopped:'已停止',expanded:'已分派子任务',removed:'已移除',retry_wait:'等待重试'};
  const stopNames = {requirements_met:'候选取证已满足',no_new_evidence:'未取得新证据',budget_exhausted:'达到尝试额度',
    provider_failure:'服务调用失败',cancelled:'已停止',needs_help:'已交回协助请求'};
  const actionNames = {search:'检索新资料',read:'阅读已有正文',reuse:'复用同伴发现',ask_help:'请求协助',finish:'提交当前结果'};
  const handoffNames = {accepted:'验收通过',partial:'交付不足',needs_help:'等待协助',failed:'执行失败',cancelled:'已停止'};
  let presetData = null;
  function skillLabel(data) {
    if (!data.skill_selected) return '';
    const name = Array.from($('direct-skill').options).find(o => o.value === data.skill_selected)?.text;
    return name ? '研究方法 ' + (data.research_skill === 'auto' ? '自动 → ' : '') + name : '';
  }
  let saved = {research_skill:'auto',research_mode:'auto',source_mode:'web',review_plan:false,budget_overrides:{}};
  let budgetEdits = {};
  let editors = [];
  let editDirty = false;
  let editorView = null;

  function updateSettingsLabel() {
    $('direct-skill').value = saved.research_skill;
    $('direct-mode').value = saved.research_mode;
    $('direct-source').value = saved.source_mode;
    $('research-settings').title = modeNames[saved.research_mode] + ' · ' + sourceNames[saved.source_mode] +
      (saved.review_plan ? ' · 审阅计划' : ' · 自动执行');
    $('research-settings').classList.toggle('custom', Object.keys(saved.budget_overrides).length > 0 || saved.review_plan);
  }
  $('direct-skill').addEventListener('change', () => {
    saved.research_skill = $('direct-skill').value;
  });
  $('direct-mode').addEventListener('change', () => {
    saved.research_mode = $('direct-mode').value;
    updateSettingsLabel();
  });
  $('direct-source').addEventListener('change', () => {
    saved.source_mode = $('direct-source').value;
    updateSettingsLabel();
  });
  function openLibrary() {
    setNav(false);
    $('kb-dialog').showModal();
    refreshKnowledge();
  }
  $('library').addEventListener('click', openLibrary);
  $('manage-kb').addEventListener('click', openLibrary);
  function fillBudget(budget) {
    $('research-searches').value = budget.max_search_calls;
    $('research-minutes').value = budget.max_elapsed_seconds === null ? '' : budget.max_elapsed_seconds / 60;
    $('research-tokens').value = budget.max_model_tokens ?? '';
    $('research-cost').value = budget.max_model_cost_usd ?? '';
    $('research-parallel').value = budget.max_parallel_tasks;
    $('research-replans').value = budget.max_replans;
  }
  function modeBudget() {
    const mode = $('research-mode').value;
    return presetData.research_modes[mode === 'auto' ? 'standard' : mode].budget;
  }
  function refreshModeBudget() {
    fillBudget({...modeBudget(), ...budgetEdits});
    const mode = $('research-mode').value;
    const text = {
      auto:'由模型结合本轮问题选择快速、标准或深度，并采用相应预算。',
      quick:'聚焦核心问题，较低推理投入，保留事实与引用核验。',
      standard:'覆盖主要维度，平衡分析、完整性检查和研究成本。',
      deep:'检查假设与冲突，增加一次独立复核，必要时在预算内定向补查一次。'
    };
    $('research-mode-description').textContent = text[mode] +
      ' 手动调整的预算会保留。设置只影响下一轮消息。' +
      (modeBudget().max_model_cost_usd === null ? ' 工作区尚未配置默认费用额度。' : '');
  }
  const budgetFields = {
    'research-searches':['max_search_calls', value => Number(value)],
    'research-minutes':['max_elapsed_seconds', value => value === '' ? null : Math.max(1,Math.round(Number(value)*60))],
    'research-tokens':['max_model_tokens', value => value === '' ? null : Number(value)],
    'research-cost':['max_model_cost_usd', value => value === '' ? null : value],
    'research-parallel':['max_parallel_tasks', value => Number(value)],
    'research-replans':['max_replans', value => Number(value)]
  };
  for (const [id, [key, parse]] of Object.entries(budgetFields)) {
    $(id).addEventListener('input', () => { budgetEdits[key] = parse($(id).value); });
  }
  $('research-budget-reset').addEventListener('click', () => {
    budgetEdits = {}; refreshModeBudget();
  });

  let refreshTimer;
  $('kb-preview').addEventListener('click', async () => {
    const q = $('kb-query').value.trim();
    if (!q) return;
    try {
      const data = await api('/api/knowledge/search', {method:'POST', body:{q}});
      $('kb-hits').replaceChildren(...data.hits.map(hit => {
        const row = document.createElement('li');
        row.textContent = hit.title + ' · ' + hit.text.slice(0, 280);
        return row;
      }));
      $('kb-status').textContent = '命中 ' + data.hits.length + ' 段';
    } catch (error) { $('kb-status').textContent = error.message; }
  });
  async function refreshKnowledge() {
    try {
      const data = await api('/api/knowledge/documents');
      const documents = data.documents || [];
      clearTimeout(refreshTimer);
      if (documents.some(item => ['queued','processing'].includes(item.status))) {
        refreshTimer = setTimeout(() => {
          if ($('kb-list').isConnected && $('kb-list').closest('dialog')?.open) refreshKnowledge();
        }, 2500);
      }
      $('kb-list').hidden = !documents.length;
      $('kb-stats').textContent = (documents.length ? documents.length + ' 篇 / ' + documents.reduce((total, item) => total + item.chunks, 0) + ' 段' : '暂无文档');
      $('kb-list').replaceChildren(...documents.map((item) => {
        const row = document.createElement('li');
        const state = {queued:'排队中', processing:'正在索引', failed:'入库失败', ready:'可用'};
        row.append(node('span',item.filename + ' · ' + item.chunks + ' 段'), tag(state[item.status] || item.status,item.status));
        if (item.status === 'failed') {
          const retry = document.createElement('button');
          retry.type = 'button'; retry.textContent = '重试';
          retry.addEventListener('click', async () => {
            try {
              await api('/api/knowledge/documents/' + encodeURIComponent(item.id) + '/retry', {method:'POST'});
              await refreshKnowledge();
            } catch (error) { $('kb-status').textContent = error.message; }
          });
          row.append(' ' + item.error, retry);
        }
        const remove = document.createElement('button');
        remove.type = 'button'; remove.className = 'secondary'; remove.textContent = '删除';
        remove.addEventListener('click', async () => {
          if (!confirm('确认删除文档“' + item.filename + '”？')) return;
          try { await api('/api/knowledge/documents/' + encodeURIComponent(item.id), {method:'DELETE'}); await refreshKnowledge(); }
          catch (error) { $('kb-status').textContent = error.message; }
        });
        row.append(remove); return row;
      }));
    } catch (error) { $('kb-status').textContent = error.message; }
  }
  $('kb-upload').addEventListener('click', async () => {
    const files = [...($('kb-file').files || [])];
    if (!files.length) { $('kb-status').textContent = '请先选择文档'; return; }
    $('kb-upload').disabled = true;
    $('kb-status').textContent = '上传中…';
    try {
      for (const file of files) {
        const form = new FormData(); form.append('file', file);
        await api('/api/knowledge/documents', {method:'POST', body:form});
      }
      $('kb-status').textContent = '已上传'; $('kb-file').value = ''; await refreshKnowledge();
    } catch (error) { $('kb-status').textContent = error.message; }
    finally { $('kb-upload').disabled = false; }
  });
  $('research-settings').addEventListener('click', async () => {
    try {
      presetData ||= await api('/api/runs/options');
      $('research-mode').value = saved.research_mode || 'auto';
      budgetEdits = structuredClone(saved.budget_overrides || {});
      $('research-source').value = saved.source_mode || 'web';
      $('research-review').checked = saved.review_plan;
      refreshModeBudget();
      $('research-options-error').textContent = '';
      $('research-dialog').showModal();
      $('research-dialog').scrollTop = 0;
    } catch(error) { notice(error.message); }
  });
  $('research-mode').addEventListener('change', refreshModeBudget);
  $('research-options-cancel').addEventListener('click', () => $('research-dialog').close());
  $('research-options-form').addEventListener('submit', (event) => {
    event.preventDefault();
    saved = {research_skill:saved.research_skill, research_mode:$('research-mode').value, source_mode:$('research-source').value,
      review_plan:$('research-review').checked, budget_overrides:structuredClone(budgetEdits)};
    updateSettingsLabel(); $('research-dialog').close();
  });

  function field(parent, text, control) {
    const label = node('label', text); label.append(control); parent.append(label); return control;
  }
  function input(value, maximum, disabled = false) {
    const control = node('input'); control.value = value; control.maxLength = maximum; control.required = true;
    control.disabled = disabled; return control;
  }
  function shortTitle(question) {
    const full = question.replace(/\s+/g,' ').trim();
    if (full.length <= 24) return full;
    const topic = full.split(/[：:；。]/)[0];
    return topic.length >= 6 && topic.length <= 24 ? topic : full.slice(0,23) + '…';
  }
  function renderEditor(view, data) {
    const waiting = data.run.status === 'awaiting_plan';
    $('plan-review').hidden = !waiting;
    if (!waiting) { view.planEditKey = null; return; }
    const key = view.id + ':' + data.plan.version;
    if (view.planEditKey === key) return;
    $('plan-save').hidden = true; view.planEditKey = key; editorView = view; editDirty = false; editors = [];
    $('plan-edit-error').textContent = ''; $('plan-edit-note').value = '';
    $('allocation-edit-basis').value = data.plan.allocation_basis || '按可独立回答的研究子问题分工';
    $('plan-review-summary').textContent = '确认研究方向后开始。展开任一项可修改范围与检索词。';
    $('plan-more').open = false;
    const tasks = data.tasks.filter(t => data.plan.task_ids.includes(t.id));
    const attempted = new Set(data.attempts.map(a => a.task_id));
    const treeRows = new Map(data.task_tree.map(row => [row.task.id,row]));
    $('plan-edit-tasks').replaceChildren(...tasks.map((task,index) => {
      const row = treeRows.get(task.id);
      const immutable = attempted.has(task.id) || ['expanded','stopped'].includes(row.status);
      const pending = ['pending','blocked'].includes(row.status);
      const group = node('details',undefined,'plan-editor');
      const heading = node('summary', (index+1) + '　' + shortTitle(task.question) + (immutable ? ' · 已执行' : ''));
      heading.title = task.question;
      group.append(heading);
      const question = field(group,'研究问题',input(task.question,1200,immutable));
      const responsibility = field(group,'负责范围',input(task.responsibility || (immutable ? '' : task.question),1000,immutable));
      const exclusions = node('textarea'); exclusions.rows = 2; exclusions.maxLength = 2407; exclusions.disabled = immutable;
      exclusions.value = (task.exclusions || []).join('\n'); exclusions.placeholder = '每行一项，可留空；最多 8 项';
      field(group,'排除范围',exclusions);
      const deliverable = field(group,'交付内容',input(task.deliverable || (immutable ? '' : task.completion_condition),1000,immutable));
      const query = field(group,'下一次检索词',input(data.planned_queries?.[task.id] || task.initial_queries[0] || task.question,400,!pending));
      const dependencies = node('select'); dependencies.multiple = true; dependencies.disabled = immutable;
      dependencies.setAttribute('aria-label','任务 ' + (index+1) + ' 的依赖');
      for (const other of tasks.filter(t => t.id !== task.id)) {
        const option = node('option',other.question); option.value = other.id; option.selected = task.depends_on.includes(other.id); dependencies.append(option);
      }
      if (dependencies.children.length) field(group,'依赖任务（可多选，无需依赖可不选）',dependencies);
      const requirements = task.requirements.map(requirement => {
        const description = field(group,'取证要求',input(requirement.description,1200,immutable || Boolean(task.parent_task_id)));
        const minimum = input(requirement.min_independent_sources,3,immutable || Boolean(task.parent_task_id));
        minimum.type = 'number'; minimum.min = '1'; minimum.max = '10';
        field(group,'至少需要的不同来源数',minimum);
        return {original:requirement,description,minimum};
      });
      const remove = node('input'); remove.type = 'checkbox'; remove.disabled = immutable;
      const removeLabel = node('label',undefined,'remove-task'); removeLabel.append(remove,document.createTextNode('从本次研究范围移除此任务')); group.append(removeLabel);
      if (row.reason) group.append(node('p',row.reason));
      editors.push({task,question,query,dependencies,requirements,remove,responsibility,exclusions,deliverable});
      return group;
    }));
  }
  $('plan-review-form').addEventListener('input', () => { editDirty = true; $('plan-save').hidden = false; });
  $('plan-review-form').addEventListener('invalid', event => {
    const panel = event.target.closest('details');
    if (panel) panel.open = true;
  }, true);
  $('plan-review-form').addEventListener('change', () => { editDirty = true; $('plan-save').hidden = false; });
  $('plan-review-form').addEventListener('submit', async (event) => {
    event.preventDefault();
    const view = editorView;
    if (!view || !current(view)) return;
    $('plan-save').disabled = true;
    const body = {version:view.runData.plan.version,note:$('plan-edit-note').value,allocation_basis:$('allocation-edit-basis').value,tasks:editors.filter(row => !row.remove.checked).map(row => ({
      id:row.task.id,question:row.question.value,query:row.query.value,
      responsibility:row.responsibility.value,exclusions:row.exclusions.value.split('\n').map(value => value.trim()).filter(Boolean),deliverable:row.deliverable.value,
      depends_on:[...row.dependencies.selectedOptions].map(option => option.value),
      requirements:row.requirements.map(r => ({...r.original,description:r.description.value,min_independent_sources:Number(r.minimum.value)}))}))};
    try {
      await api(runPath(view.id,'/plan'),{method:'PUT',body,signal:view.controller.signal});
      if (current(view)) await refreshRun(view);
    } catch(error) { if (current(view)) $('plan-edit-error').textContent = error.message; }
    finally { $('plan-save').disabled = false; }
  });
  $('plan-approve').addEventListener('click', async () => {
    const view = editorView;
    if (!view || !current(view)) return;
    if (editDirty) { $('plan-edit-error').textContent = '请先保存修改，再批准当前版本。'; return; }
    $('plan-approve').disabled = true;
    try {
      await api(runPath(view.id,'/plan/approve'),{method:'POST',body:{version:view.runData.plan.version},signal:view.controller.signal});
      if (current(view)) await openRun(view.conversationId,view.id);
    } catch(error) { if (current(view)) $('plan-edit-error').textContent = error.message; }
    finally { $('plan-approve').disabled = false; }
  });

  function renderTree(view, data) {
    const rows = data.task_tree || [];
    const opened = new Set([...$('tasks').querySelectorAll('details[open][data-view]')].map(item => item.dataset.view));
    function disclosure(taskId,kind,title) {
      const item=node('details',undefined,'task-meta'); item.dataset.view=taskId+':'+kind;item.open=opened.has(item.dataset.view);
      item.append(node('summary',title));return item;
    }
    const active = rows.filter(row => !['expanded','removed'].includes(row.status));
    const coverage = data.question_coverage;
    $('coverage-list').replaceChildren(...(coverage?.items || []).map(item =>
      node('li', (item.covered ? '已覆盖 · ' : '证据不足 · ') + item.question)));
    const waiting = data.run.status === 'awaiting_plan';
    $('timeline').hidden = waiting || !rows.length;
    if (data.report && !view.timelineCollapsed) {
      $('timeline').open = false;
      view.timelineCollapsed = true;
    }
    const info = data.diagnostics || {};
    const seconds = Math.floor(data.elapsed_seconds || 0);
    $('research-stage').textContent = [data.stage, (info.source_snapshots || 0) + ' 个来源',
      (seconds >= 60 ? Math.floor(seconds/60)+'分' : '') + seconds%60+'秒'].filter(Boolean).join(' · ');
    const accepted=active.filter(row=>row.handoff?.state==='accepted' || (!row.handoff && row.status==='verified')).length;
    const total = coverage?.total || active.length;
    const done = coverage?.total ? coverage.covered : accepted;
    $('progress-count').textContent = total ? (coverage?.total ? '问题已覆盖 ' : '已完成 ') + done + ' / ' + total : '';
    $('completion').max = total || 1; $('completion').value = done; $('completion').hidden = !total;
    const visited = new Set();
    function branch(row,number) {
      visited.add(row.task.id);
      const li = node('li',undefined,'task-branch');
      li.dataset.state = row.status;
      const head = node('div',undefined,'task-head');
      const rateLimited=row.status==='failed' && row.error?.message?.includes('HTTP 429');
      const failureLabel=rateLimited?(row.error.message.includes('MCP')?'搜索工具限流':'模型限流'):(taskNames[row.status] || row.status);
      const title = node('span', shortTitle(row.task.question), 'task-label');
      title.title = row.task.question;
      head.append(title,tag(failureLabel,row.status));
      const detailBox = disclosure(row.task.id,'task','');
      detailBox.classList.add('task-info');
      detailBox.firstChild.append(head);
      detailBox.append(node('p',row.task.question,'task-meta'));
      li.append(detailBox);
      detailBox.append(node('p','尝试 ' + row.attempts + ' 次 · 候选发现 ' + row.findings + ' 条 · 检索/提取 ' + row.searches + ' 次 · ' + row.tokens + ' Token','task-meta'));
      if (row.handoff) {
        const text = row.handoff.state==='partial' && !row.handoff.reviewed_at ? '待总控验收' : handoffNames[row.handoff.state];
        detailBox.append(node('p','交接：'+(text || row.handoff.state)+(row.retries ? ' · 本周期自动重试 '+row.retries+' 次' : ''),'task-meta'));
      }
      if (row.decisions?.length) {
        const last=row.decisions.at(-1);
        const detail=disclosure(row.task.id,'decisions','动作记录 · '+(actionNames[last.action] || last.action));
        const list=node('ol');
        for (const decision of row.decisions) list.append(node('li','第 '+decision.step+' 步：'+(actionNames[decision.action]||decision.action)+'；'+decision.reason));
        detail.append(list);detailBox.append(detail);
      }
      if (row.progress?.length) {
        const total=row.progress.reduce((value,p)=>({sources:value.sources+p.new_sources,evidence:value.evidence+p.new_evidence,resolved:value.resolved+p.resolved_requirements}),{sources:0,evidence:0,resolved:0});
        detailBox.append(node('p','本次进展：新增来源 '+total.sources+' · 新增原文证据 '+total.evidence+' · 已补要求 '+total.resolved,'task-meta'));
      }
      if (row.task.responsibility || row.task.exclusions?.length || row.task.deliverable) {
        const boundary = disclosure(row.task.id,'contract','职责与交付');
        boundary.append(node('p','负责：' + (row.task.responsibility || row.task.question)));
        if (row.task.exclusions?.length) boundary.append(node('p','排除：' + row.task.exclusions.join('；')));
        boundary.append(node('p','交付：' + (row.task.deliverable || row.task.completion_condition))); detailBox.append(boundary);
      }
      if (row.reason || row.stop_reason) detailBox.append(node('p',row.reason || row.error?.message || stopNames[row.stop_reason] || row.stop_reason,'task-meta'));
      if (row.gaps.length && row.status !== 'removed') {
        const detail = disclosure(row.task.id,'gaps','待核实 ' + row.gaps.length + ' 项');
        const list = node('ul',undefined,'task-gap'); for (const gap of row.gaps) list.append(node('li',gap)); detail.append(list); detailBox.append(detail);
      }
      if (data.run.status === 'running' && ['pending','blocked','running','retry_wait'].includes(row.status)) {
        const stop = makeButton('停止此任务',async () => {
          stop.disabled = true;
          try { await api(runPath(view.id,'/tasks/'+encodeURIComponent(row.task.id)+'/stop'),{method:'POST',signal:view.controller.signal}); if (current(view)) await refreshRun(view); }
          catch(error) { if (current(view)) notice(error.message); }
          finally { stop.disabled = false; }
        },'secondary task-stop'); detailBox.append(stop);
      }
      const children = rows.filter(other => other.task.parent_task_id === row.task.id && !visited.has(other.task.id));
      if (children.length) { const list = node('ul',undefined,'task-children'); children.forEach((child,index) => list.append(branch(child,number+'.'+(index+1)))); li.append(list); }
      return li;
    }
    $('tasks').replaceChildren(...rows.filter(row => !row.task.parent_task_id).map((row,index) => branch(row,String(index+1))));
  }
  updateSettingsLabel();
  window.researchControls = {
    skillLabel,
    resetSkill() {
      saved.research_skill = 'auto';
      updateSettingsLabel();
    },
    options:() => structuredClone(saved),
    render(view,data) {
      if (!view.researchSettingsInitialized) {
        saved = {research_skill:data.research_skill || 'auto', research_mode:data.research_mode || (data.depth === 'custom' ? 'standard' : data.depth),
          source_mode:data.source_mode || 'web', review_plan:data.review_plan,
          budget_overrides:data.research_mode ? (data.mode_budget_overrides || {}) : data.run.budget}; updateSettingsLabel(); view.researchSettingsInitialized = true;
      }
      const budget = data.run.budget;
      $('scheduler-status').hidden = !data.tasks.length;
      const scheduler=data.scheduler || {};
      $('scheduler-status').textContent='总控调度：运行中 '+(scheduler.active_attempts || 0)+' / '+(scheduler.parallel_limit || budget.max_parallel_tasks)+' · 待处理 '+(scheduler.pending_tasks || 0)+' · 连续无收益计划 '+(scheduler.stagnant_cycles || 0);
      const messages=data.agent_messages || [];
      $('agent-collaboration').hidden=!messages.length;
      const names=new Map(data.tasks.map(t=>[t.id,t.question]));
      $('dependencies').hidden = !data.tasks.length;
      $('dependency-list').replaceChildren(...data.tasks.map(task => {
        const row = node('li');
        const needs = (task.depends_on || []).map(id => names.get(id)).filter(Boolean);
        const progress = data.progress_by_task?.[task.id] || [];
        row.append(node('strong', task.question), node('p', needs.length ? '依赖 · ' + needs.join('、') : '可独立执行'));
        for (const step of progress) {
          row.append(node('p', '第 ' + step.step + ' 轮 · 新增来源 ' + step.new_sources +
            ' · 新增证据 ' + step.new_evidence + ' · 解决问题 ' + step.resolved_requirements));
        }
        return row;
      }));
      $('agent-messages').replaceChildren(...messages.map(message=>{
        const row=node('li');
        const kind={help:'求助',handoff:'交接',blocked:'依赖受阻'}[message.kind] || message.kind;
        row.append(node('strong',kind+' · '+(names.get(message.sender_task_id) || '子任务')+' → '+(names.get(message.receiver_task_id) || '总控')));
        const content=message.content.replace(/^(accepted|partial|needs_help|failed|cancelled)：/,(_,key)=>(handoffNames[key] || key)+'：');
        row.append(node('p',content),node('span',message.handled?'已处理':'待处理'));return row;
      }));
      $('allocation-summary').hidden = !data.plan;
      $('allocation-basis').textContent = data.plan?.allocation_basis || '按可独立回答的研究子问题分工';
      $('allocation-notes').replaceChildren(...(data.plan?.allocation_notes || []).map(text => node('li',text)));
      const selected = data.research_mode === 'auto'
        ? '自动 → ' + (modeNames[data.mode_selected] || '判断中') : (modeNames[data.mode_selected || data.research_mode] || depthNames[data.depth] || '标准');
      const method = skillLabel(data);
      $('research-mode-status').replaceChildren(node('span', '研究模式 · ' + selected));
      if (method) $('research-mode-status').append(node('span',method));
      const reviewNames = {passed:'独立复核通过',supplementing:'独立复核要求定向补查',supplement_verified:'复核补查已核验',
        incomplete:'独立复核仍有缺口',unavailable:'独立复核未完成'};
      $('deep-review-status').hidden = !data.deep_review?.status;
      $('deep-review-status').textContent = reviewNames[data.deep_review?.status] || '';
      $('budget-progress').textContent = selected + ' · 本轮检索/提取 ' + data.usage.searches + '/' + budget.max_search_calls +
        ' · 已执行 ' + Math.floor(data.elapsed_seconds || 0) + ' 秒/' + (budget.max_elapsed_seconds === null ? '不限' : budget.max_elapsed_seconds + ' 秒') +
        ' · Token 预算 ' + data.usage.budget_tokens + '/' + (budget.max_model_tokens ?? '不限') +
        ' · 费用上限 ' + (budget.max_model_cost_usd === null ? '未设置' : '$' + budget.max_model_cost_usd) +
        ' · 资料复用 ' + (data.reuse?.retrieval || 0) + ' 次 · 发现复用 ' + (data.reuse?.findings || 0) + ' 条';
      renderEditor(view,data); renderTree(view,data);
    }
  };
})();
