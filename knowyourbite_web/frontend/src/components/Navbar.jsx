import { NavLink } from 'react-router-dom'
import './Navbar.css'

export default function Navbar() {
    return (
        <nav className="navbar">
            <div className="navbar__inner container">
                <NavLink to="/" className="navbar__logo">
                    <span className="navbar__logo-text">KnowYour<span className="navbar__logo-accent">Bite</span></span>
                </NavLink>

                <ul className="navbar__links">
                    <li><NavLink to="/" end className={({ isActive }) => isActive ? 'navbar__link active' : 'navbar__link'}>Home</NavLink></li>
                    <li><NavLink to="/analyze" className={({ isActive }) => isActive ? 'navbar__link active' : 'navbar__link'}>Analyzer</NavLink></li>
                    <li><NavLink to="/explore" className={({ isActive }) => isActive ? 'navbar__link active' : 'navbar__link'}>Explorer</NavLink></li>
                    <li><NavLink to="/about" className={({ isActive }) => isActive ? 'navbar__link active' : 'navbar__link'}>About</NavLink></li>
                </ul>
            </div>
        </nav>
    )
}
