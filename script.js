/* 
 * Minimal Autograd Engine 
 * Inspired by Karpathy's Micrograd
 */

class Value {
    constructor(data, _children = [], _op = '', label = '') {
        this.data = data;
        this.grad = 0;
        this._backward = () => {};
        this._prev = new Set(_children);
        this._op = _op;
        this.label = label;
    }

    add(other) {
        other = other instanceof Value ? other : new Value(other);
        const out = new Value(this.data + other.data, [this, other], '+');
        
        out._backward = () => {
            this.grad += 1.0 * out.grad;
            other.grad += 1.0 * out.grad;
        };
        return out;
    }

    mul(other) {
        other = other instanceof Value ? other : new Value(other);
        const out = new Value(this.data * other.data, [this, other], '*');

        out._backward = () => {
            this.grad += other.data * out.grad;
            other.grad += this.data * out.grad;
        };
        return out;
    }

    tanh() {
        const x = this.data;
        const t = (Math.exp(2*x) - 1) / (Math.exp(2*x) + 1);
        const out = new Value(t, [this], 'tanh');

        out._backward = () => {
            this.grad += (1 - t*t) * out.grad;
        };
        return out;
    }

    backward() {
        const topo = [];
        const visited = new Set();
        const buildTopo = (v) => {
            if (!visited.has(v)) {
                visited.add(v);
                for (const child of v._prev) buildTopo(child);
                topo.push(v);
            }
        };
        buildTopo(this);
        
        this.grad = 1.0;
        for (let i = topo.length - 1; i >= 0; i--) {
            topo[i]._backward();
        }
    }
}

/* Neural Net Modules */

class Neuron {
    constructor(nin) {
        this.w = Array(nin).fill(0).map(() => new Value(Math.random() * 2 - 1));
        this.b = new Value(Math.random() * 2 - 1);
    }

    call(x) {
        // w * x + b
        let act = this.b;
        for (let i = 0; i < this.w.length; i++) {
            act = act.add(this.w[i].mul(x[i]));
        }
        return act.tanh();
    }

    parameters() {
        return [...this.w, this.b];
    }
}

class Layer {
    constructor(nin, nout) {
        this.neurons = Array(nout).fill(0).map(() => new Neuron(nin));
    }

    call(x) {
        const out = this.neurons.map(n => n.call(x));
        return out.length === 1 ? out[0] : out;
    }

    parameters() {
        return this.neurons.flatMap(n => n.parameters());
    }
}

class MLP {
    constructor(nin, nouts) {
        const sz = [nin, ...nouts];
        this.layers = [];
        for (let i = 0; i < nouts.length; i++) {
            this.layers.push(new Layer(sz[i], sz[i+1]));
        }
        this.cachedGraph = null; // Store nodes for viz
    }

    call(x) {
        this.cachedGraph = []; // Reset graph storage
        
        // Input Layer nodes (just Values)
        let activation = x.map(val => new Value(val, [], 'input'));
        this.cachedGraph.push(activation);

        for (const layer of this.layers) {
            // For simple linear connection viz, act is next layer inputs
            const outputs = layer.neurons.map(n => n.call(activation));
            // Ensure array consistency
            activation = Array.isArray(outputs) ? outputs : [outputs];
            this.cachedGraph.push(activation);
        }
        return activation.length === 1 ? activation[0] : activation;
    }

    parameters() {
        return this.layers.flatMap(l => l.parameters());
    }
    
    zeroGrad() {
        for (const p of this.parameters()) {
            p.grad = 0;
        }
    }

    step(learningRate = 0.1) {
        for (const p of this.parameters()) {
            p.data += -learningRate * p.grad;
        }
    }
}

/* Visualization Engine */

const app = {
    net: null,
    inputs: [1.0, 0.5], // x1, x2 (Static for demo)
    target: 1.0,        // y target
    lastOutput: null,
    container: document.getElementById('network-container'),
    svg: document.getElementById('connections-layer'),
    mathDisplay: document.getElementById('math-display'),
    
    init() {
        // Create 2 Input -> 3 Hidden -> 1 Output network
        this.net = new MLP(2, [3, 1]); // simple topology
        this.render();
        this.bindEvents();
    },

    bindEvents() {
        document.getElementById('btn-forward').addEventListener('click', () => this.runForward());
        document.getElementById('btn-backward').addEventListener('click', () => this.runBackward());
        document.getElementById('btn-step').addEventListener('click', () => this.trainStep());
        
        // Handle window resize
        window.addEventListener('resize', () => this.drawConnections());
    },

    render() {
        // Clear previous nodes (except svg)
        const existingLayers = this.container.querySelectorAll('.layer');
        existingLayers.forEach(el => el.remove());

        // We run a forward pass once to generate the graph structure
        this.lastOutput = this.net.call(this.inputs);
        const layers = this.net.cachedGraph; // [[inputs], [hidden], [output]]

        layers.forEach((layerValues, layerIdx) => {
            const layerDiv = document.createElement('div');
            layerDiv.className = 'layer';
            layerDiv.dataset.layerIndex = layerIdx;

            layerValues.forEach((val, nodeIdx) => {
                const node = document.createElement('div');
                node.className = 'node';
                node.innerHTML = `<span class="node-value">${val.data.toFixed(2)}</span>`;
                node.id = `node-${layerIdx}-${nodeIdx}`;
                
                // Interaction
                node.addEventListener('mouseenter', () => this.showMath(val, layerIdx));
                
                layerDiv.appendChild(node);
                
                // Attach DOM element to Value for easy access
                val._domElement = node; 
            });

            this.container.appendChild(layerDiv);
        });

        // Wait for DOM to settle then draw lines
        setTimeout(() => this.drawConnections(), 50);
    },

    drawConnections() {
        this.svg.innerHTML = ''; // Clear lines
        const layers = this.net.cachedGraph;

        for (let i = 0; i < layers.length - 1; i++) {
            const currentLayer = layers[i];
            const nextLayer = layers[i+1];

            currentLayer.forEach((srcNode, srcIdx) => {
                nextLayer.forEach((destNode, destIdx) => {
                    const rect1 = srcNode._domElement.getBoundingClientRect();
                    const rect2 = destNode._domElement.getBoundingClientRect();
                    const containerRect = this.container.getBoundingClientRect();

                    // Calculate relative centers
                    const x1 = rect1.left + rect1.width/2 - containerRect.left;
                    const y1 = rect1.top + rect1.height/2 - containerRect.top;
                    const x2 = rect2.left + rect2.width/2 - containerRect.left;
                    const y2 = rect2.top + rect2.height/2 - containerRect.top;

                    // Create line
                    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
                    line.setAttribute('x1', x1);
                    line.setAttribute('y1', y1);
                    line.setAttribute('x2', x2);
                    line.setAttribute('y2', y2);
                    line.setAttribute('stroke', '#475569');
                    line.setAttribute('stroke-width', '2');
                    line.classList.add('connection-line');
                    line.id = `line-${i}-${srcIdx}-${destIdx}`;
                    
                    this.svg.appendChild(line);
                });
            });
        }
    },

    async runForward() {
        this.resetHighlights();
        
        // Recalculate values
        this.lastOutput = this.net.call(this.inputs);
        const layers = this.net.cachedGraph;
        
        // Animate
        for (let i = 0; i < layers.length; i++) {
            // Highlight Layer
            layers[i].forEach(node => {
                const el = node._domElement;
                el.classList.add('active-forward');
                el.querySelector('.node-value').textContent = node.data.toFixed(2);
            });

            // Animate Packets to next layer
            if (i < layers.length - 1) {
                await this.animatePackets(i, layers[i], layers[i+1], 'forward');
            }
            
            await new Promise(r => setTimeout(r, 400));
        }

        document.getElementById('btn-backward').disabled = false;
        document.getElementById('btn-forward').disabled = true;
    },

    async runBackward() {
        this.net.zeroGrad();
        // Loss function: (out - target)^2
        const loss = this.lastOutput.add(new Value(-this.target)).mul(this.lastOutput.add(new Value(-this.target)));
        loss.backward();

        const layers = this.net.cachedGraph;

        // Iterate backwards for visualization
        for (let i = layers.length - 1; i >= 0; i--) {
            // Highlight Layer
            layers[i].forEach(node => {
                const el = node._domElement;
                el.classList.add('active-backward');
                // Could show gradient briefly
            });

            // Animate Packets to previous layer
            if (i > 0) {
                await this.animatePackets(i-1, layers[i-1], layers[i], 'backward');
            }
            
            await new Promise(r => setTimeout(r, 400));
        }

        document.getElementById('btn-backward').disabled = true;
        document.getElementById('btn-forward').disabled = false;
        
        // Show validation
        console.log("Loss:", loss.data);
        console.log("Input Gradient:", this.net.cachedGraph[0][0].grad);
    },
    
    async trainStep() {
        await this.runForward();
        await new Promise(r => setTimeout(r, 200));
        await this.runBackward();
        this.net.step(0.1);
        
        // Re-render to update connection weights (if we visualized thickness) or values
        // For now just update texts
        this.net.cachedGraph.forEach(layer => {
            layer.forEach(node => {
                node._domElement.querySelector('.node-value').textContent = node.data.toFixed(2);
                node._domElement.className = 'node'; // reset classes
            });
        });
        document.getElementById('btn-forward').disabled = false;
    },

    animatePackets(layerIdx, srcNodes, destNodes, direction) {
        return new Promise(resolve => {
            // Visualize data flow
            const containerRect = this.container.getBoundingClientRect();
            
            // For every connection, spawn a particle
            srcNodes.forEach((src, sIdx) => {
                destNodes.forEach((dest, dIdx) => {
                    const rect1 = src._domElement.getBoundingClientRect();
                    const rect2 = dest._domElement.getBoundingClientRect();
                    
                    const p1 = {
                        x: rect1.left + rect1.width/2 - containerRect.left,
                        y: rect1.top + rect1.height/2 - containerRect.top
                    };
                    const p2 = {
                        x: rect2.left + rect2.width/2 - containerRect.left,
                        y: rect2.top + rect2.height/2 - containerRect.top
                    };
                    
                    const start = direction === 'forward' ? p1 : p2;
                    const end = direction === 'forward' ? p2 : p1;
                    const color = direction === 'forward' ? '#22d3ee' : '#f472b6';

                    this.createParticle(start, end, color);
                });
            });
            
            setTimeout(resolve, 600); // Wait for animation
        });
    },

    createParticle(start, end, color) {
        const particle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
        particle.setAttribute('r', '4');
        particle.setAttribute('fill', color);
        particle.setAttribute('cx', start.x);
        particle.setAttribute('cy', start.y);
        particle.classList.add('pulse-packet');
        this.svg.appendChild(particle);

        const animDuration = 600;
        const startTime = performance.now();

        const animate = (time) => {
            const elapsed = time - startTime;
            const progress = Math.min(elapsed / animDuration, 1);
            
            const currentX = start.x + (end.x - start.x) * progress;
            const currentY = start.y + (end.y - start.y) * progress;

            particle.setAttribute('cx', currentX);
            particle.setAttribute('cy', currentY);

            if (progress < 1) {
                requestAnimationFrame(animate);
            } else {
                particle.remove();
            }
        };
        requestAnimationFrame(animate);
    },

    resetHighlights() {
        document.querySelectorAll('.node').forEach(n => {
            n.classList.remove('active-forward', 'active-backward');
        });
    },

    showMath(node, layerIdx) {
        if (!node) return;
        this.mathDisplay.innerHTML = `
            <div class="math-item">
                <strong>Node Info (Layer ${layerIdx})</strong>
            </div>
            <div class="math-item label-val">
                Value (v): ${node.data.toFixed(4)}
            </div>
            <div class="math-item label-grad">
                Gradient (∂L/∂v): ${node.grad.toFixed(4)}
            </div>
            <div class="math-item" style="color: #94a3b8; font-size: 0.8rem; margin-top: 5px;">
                Operation: ${node._op || 'Input'}
            </div>
        `;
    }
};

// Start
app.init();
