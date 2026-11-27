/* Conversation/report search is independent from source ingestion. */
(() => {
  const dialog=document.getElementById('history-search-dialog');
  const query=document.getElementById('history-query');
  const results=document.getElementById('history-results');
  const more=document.getElementById('history-results-more');
  const status=document.getElementById('history-search-status');
  let rows=[],offset=0,version=0,activeQuery='';
  function open(){ dialog.showModal();query.focus(); }
  function close(){ version++;dialog.close(); }
  async function search(append=false){
    const text=query.value.trim();if(!text)return;
    if(append && text!==activeQuery)append=false;
    const current=++version;
    if(!append){rows=[];offset=0;activeQuery=text;results.replaceChildren();}
    status.textContent='正在搜索…';more.disabled=true;
    try{
      const found=await api('/api/conversations/search?q='+encodeURIComponent(text)+'&offset='+offset+'&limit=30');
      if(current!==version)return;
      rows=append?[...rows,...found]:found;offset=rows.length;more.hidden=found.length<30;
      results.replaceChildren(...rows.map(row=>{
        const card=node('article',undefined,'history-card');
        card.append(node('h3',row.question),node('p',row.excerpt,'history-excerpt'));
        card.append(makeButton('打开对应轮次',()=>{close();openRun(row.conversation_id,row.run_id);}));
        return card;
      }));
      status.textContent=rows.length?'已找到 '+rows.length+' 条匹配。':'未找到匹配的对话、回答或报告。';
    }catch(error){if(current===version)status.textContent=error.message;}
    finally{if(current===version)more.disabled=false;}
  }
  document.getElementById('history-search-open').addEventListener('click',open);
  document.getElementById('history-search-close').addEventListener('click',close);
  dialog.addEventListener('cancel',()=>{version++;});
  document.getElementById('history-search-form').addEventListener('submit',event=>{event.preventDefault();search();});
  more.addEventListener('click',()=>search(true));
  document.addEventListener('keydown',event=>{
    if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==='k'){
      event.preventDefault();if(!dialog.open)open();
    }
  });
})();
