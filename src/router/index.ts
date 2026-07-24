import { createRouter, createWebHashHistory } from 'vue-router'

const router = createRouter({
  history: createWebHashHistory(),
  routes: [
    {
      path: '/',
      redirect: '/demo',
    },
    {
      path: '/demo',
      name: 'portfolio-demo',
      component: () => import('../views/PortfolioDemo.vue'),
    },
    {
      path: '/agent',
      name: 'agent',
      component: () => import('../views/AgentM1.vue'),
    },
    {
      path: '/:pathMatch(.*)*',
      redirect: '/demo',
    },
  ],
})

export default router
