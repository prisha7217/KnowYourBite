import './Footer.css'

export default function Footer() {
    return (
        <footer className="footer">
            <div className="container footer__inner">
                <div className="footer__left">
                    <span className="footer__brand">KnowYour<span className="footer__accent">Bite</span></span>
                    <p className="footer__tagline">FSSAI Food Additive Regulatory Compliance</p>
                </div>
                <div className="footer__right">
                    <p className="footer__copy">&copy; {new Date().getFullYear()} KnowYourBite · Semester 6 Project</p>
                </div>
            </div>
        </footer>
    )
}
