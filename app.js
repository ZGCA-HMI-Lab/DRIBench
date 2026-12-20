const $ = selector => document.querySelector(selector)
const [group,scene] = document.querySelectorAll('select')
function render() {
  const index = group.selectedIndex
  $('#scores').classList.toggle('success',index===0)
  const {groups,rows} = metrics[index]
  const columns = ['Method',...groups]
  const title = index ? 'Behavioral diagnostics' : 'Task success rates'
  $('#scores').innerHTML = '<caption>'+title+' under Easy2Hard (%) · '+scene.selectedOptions[0].textContent+'</caption><thead><tr>'+columns.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map(row=>'<tr><td>'+row[0].replace('π0.5','π<sub>0.5</sub>')+'</td>'+groups.map((_,j)=>{
      const value = row[2+3*j+scene.selectedIndex]
      const best = !index && +value === Math.max(...rows.map(r=>+r[2+3*j+scene.selectedIndex]))
      return '<td>'+(best?'<strong>'+value+'</strong>':value)+'</td>'
    }).join('')+'</tr>').join('')+'</tbody>'
  $('#csv').href='assets/'+(index?'interaction_diagnostics':'main_results')+'.csv'
  const notes = index
    ? ['Start rates cover all sequential trials.', 'Interaction failure rates cover only failed collaborative trials.']
    : []
  $('#note').hidden = !notes.length
  $('#note').innerHTML = notes.map(note => '<li>'+note+'</li>').join('')
}
group.onchange=scene.onchange=render
render()
$('#copy').onclick=async function(){
  try {
    await navigator.clipboard.writeText($('pre').textContent)
    this.textContent='Copied'
  } catch {
    window.getSelection().selectAllChildren($('pre'))
    this.textContent='Text selected'
  }
  setTimeout(()=>this.textContent='Copy BibTeX',2200)
}
const links = [...document.querySelectorAll('nav a')]
function highlight() {
  const current = links.filter(link=>$(link.hash).getBoundingClientRect().top<=125).pop()
  links.forEach(link=>link.classList.toggle('active',link===current))
}
window.addEventListener('scroll',highlight,{passive:true})
highlight()
