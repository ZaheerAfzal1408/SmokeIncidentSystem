import React from 'react';
import { Shield, Server, Database, Thermometer, Droplets, AlertTriangle, CheckCircle2 } from 'lucide-react';

const Sidebar = () => {
    return (
        <aside className="foreman-sidebar">
            {/* Brand */}
            <div className="sb-brand">
                <div className="sb-logo">
                    <Shield size={20} fill="white" stroke="none" />
                </div>
                <div>
                    <h2 className="sb-title">The Foreman</h2>
                    <div className="sb-online">
                        <span className="dot-pulse" />
                        System Online
                    </div>
                </div>
            </div>

            {/* Network Status */}
            <div className="sb-section">
                <p className="sb-label">Network Status</p>
                <div className="net-item">
                    <span className="net-left"><Server size={13} /> Gateway API</span>
                    <span className="pill pill-green">Connected</span>
                </div>
                <div className="net-item">
                    <span className="net-left"><Database size={13} /> PostgreSQL</span>
                    <span className="pill pill-green">Connected</span>
                </div>
            </div>

            <div className="sb-divider" />

            {/* Monitored Nodes */}
            <div className="sb-section">
                <p className="sb-label">Monitored Nodes</p>

                <div className="node-card">
                    <div className="nc-head">
                        <span className="nc-name"><AlertTriangle size={14} /> Smoke Zones</span>
                        <span className="pill pill-active">Active</span>
                    </div>
                    <p className="nc-sub">Monitoring all facility rooms</p>
                </div>
            </div>
        </aside>
    );
};

export default Sidebar;