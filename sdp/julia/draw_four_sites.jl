# Render the same offsets used for the L=10 Fourier basis. Write SVG to stdout.
include("fourier.jl")

function panel(index, name, title, edges; vertical=false)
    seed = Fourier.FOUR_SITES[name]
    if vertical
        seed = [(y,x) for (x,y) in seed]
    end
    x0, y0 = minimum(first,seed), minimum(last,seed)
    sites = [(x-x0,y-y0) for (x,y) in seed]
    @assert length(unique(sites)) == 4 && all(0<=x<4 && 0<=y<4 for (x,y) in sites)
    row, col = divrem(index-1,4)
    println("""  <g transform="translate($(42+204col) $(54+204row))" data-basis="$name">
    <text x="60" y="-26" font-size="16" font-weight="bold">$title</text>
    <use href="#grid"/>""")
    for (i,j) in edges
        x,y = sites[i]
        u,v = sites[j]
        d = (x-u)^2+(y-v)^2
        @assert d in (1,2)
        style = d == 1 ? "nearest" : "diagonal"
        println("""    <path class="$style" d="M$(40x) $(40y)L$(40u) $(40v)"/>""")
    end
    for (x,y) in sites
        label = "ABCDEFGHJKLMNOPQ"[4y+x+1]
        println("""    <use href="#site" x="$(40x)" y="$(40y)"/><text x="$(40x)" y="$(40y+5)">$label</text>""")
    end
    println("  </g>")
end

println("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 816 612" width="816" height="612" role="img" aria-labelledby="title desc">
  <title id="title">四点算符的空间构型</title>
  <desc id="desc">五种最近邻连通形状、三种对角构型与三种分离键构型。直线型展示两个方向。蓝色实线表示最近邻键，橙色虚线表示对角键。</desc>
  <style>
    text {font-family: 'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif; text-anchor: middle; fill: #182d46}
    .nearest {stroke: #185faa; stroke-width: 3}
    .diagonal {stroke: #ba560e; stroke-width: 3; stroke-dasharray: 6 4}
  </style>
  <defs>
    <circle id="site" r="13" stroke="#185faa" stroke-width="1.8" fill="#e6f1ff"/>
    <g id="row" fill="#adbdcd"><circle r="3"/><circle cx="40" r="3"/><circle cx="80" r="3"/><circle cx="120" r="3"/></g>
    <g id="grid"><use href="#row"/><use href="#row" y="40"/><use href="#row" y="80"/><use href="#row" y="120"/></g>
  </defs>
  <rect width="816" height="612" fill="white"/>
  <path d="M204 8V604M408 8V604M612 8V604M8 204H808M8 408H808" stroke="#dae3ed"/>""")
chain = [(1,2),(2,3),(3,4)]
pairs = [(1,2),(3,4)]
panel(1,"plaquette","方格",[(1,2),(2,4),(4,3),(3,1)])
panel(2,"diamond","菱形",[(1,2),(2,3),(3,4),(4,1)])
panel(3,"line4","水平直线",chain)
panel(4,"line4","竖直直线",chain; vertical=true)
panel(5,"diagonal","对角直线",chain)
panel(6,"parallel","两条最近邻键",pairs)
panel(7,"diagpair","两条对角键",pairs)
panel(8,"tee","T 型",[(1,2),(2,3),(2,4)])
panel(9,"zigzag","Z 型",chain)
panel(10,"ell","L 型",chain)
panel(11,"diagbend","对角折线",chain)
panel(12,"mixed","最近邻键与对角键",pairs)
println("</svg>")
